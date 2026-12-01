"""Final-GNN2 scoring engine: places a NEW bank-account application into the heterogeneous
graph (Application <-> Device/Email/Zip/Behavior hubs) and scores it with the trained
Hetero-GATv2 ensemble. Used by the Streamlit app and by the notebook's export self-check."""
import json
import os
import numpy as np
import torch
from model import BankFraudHGAT


class FraudEngine:
    def __init__(self, bundle_dir, device="cpu"):
        self.dir = bundle_dir
        self.device = torch.device(device)
        with open(os.path.join(bundle_dir, "meta.json")) as f:
            self.meta = m = json.load(f)
        g = np.load(os.path.join(bundle_dir, "graph.npz"))
        self.x_app = g["x_app"]                     # float16, standardized model inputs
        self.y = g["y"].astype(np.int8)
        self.split = g["split"]
        self.keep = np.array(m["keep"])
        self.mu = np.array(m["mu"], np.float32)
        self.sd = np.array(m["sd"], np.float32)
        self.enc = m["encoder"]
        self.feature_names = m["feature_names"]
        self.th = m["thresholds"]
        self.hubs = {}
        for hub, (fwd, rev, node) in m["hubs"].items():
            local = g[f"local_{hub}"].astype(np.int64)
            key = g[f"key_{hub}"]
            n_h = int(local.max()) + 1
            order = np.argsort(local, kind="stable")
            indptr = np.zeros(n_h + 1, np.int64)
            np.add.at(indptr, local + 1, 1)
            indptr = np.cumsum(indptr)
            kh = np.unique(np.stack([key, local], 1), axis=0)  # (key, hub) pairs
            k2h = {}
            for k, h in kh:
                k2h.setdefault(int(k), []).append(int(h))
            self.hubs[hub] = {"fwd": fwd, "rev": rev, "node": node, "local": local,
                              "members": order, "indptr": indptr,
                              "x": g[f"hubx_{hub}"].astype(np.float32), "k2h": k2h,
                              "extra": {}}  # hub_id -> list of new account vectors added live
        self.edge_types = [tuple(e) for e in m["edge_types"]]
        meta_t = (m["node_types"], self.edge_types)
        cfg = m["cfg"]
        self.models = []
        for s in m["seeds"]:
            net = BankFraudHGAT(meta_t, m["in_dims"], cfg["HIDDEN_DIM"], cfg["GAT_HEADS"],
                                cfg["NUM_LAYERS"], cfg["DROPOUT"], cfg["ATTN_DROPOUT"])
            net.load_state_dict(torch.load(os.path.join(bundle_dir, f"model_seed{s}.pt"),
                                           map_location="cpu"))
            self.models.append(net.to(self.device).eval())
        self.n_nb = int(cfg["NUM_NEIGHBORS"][-1])

    # ------------------------------------------------------------------ encoding
    def encode(self, raw):
        """raw BAF fields (dict) -> processed 65-dim vector (same space as the training CSVs)."""
        m = self.meta
        v = np.zeros(m["n_feats"], np.float64)
        for j, e in enumerate(self.enc):
            t = e["type"]
            if t == "num":
                x = float(raw[e["raw"]])
                if x < 0 and e.get("missing_value") is not None:
                    v[j] = e["missing_value"]
                elif e["kind"] == "map":
                    src = np.array(e["src"])
                    v[j] = e["dst"][int(np.abs(src - x).argmin())]
                else:
                    v[j] = np.interp(x, e["xp"], e["fp"])
            elif t == "ind":
                x = float(raw[e["raw"]])
                on = (x == 1) if e["cond"] == "eq1" else (x < 0)
                v[j] = e["hi"] if on else e["lo"]
            elif t == "onehot":
                cat = str(raw[e["raw"]])
                v[j] = 1.0 if e["category"] == cat else 0.0
            else:
                v[j] = e["value"]
        # an unseen category falls into the block's spare column, if it has one
        for block, (a, b) in m["L"]["cat"].items():
            if v[a:b].sum() == 0:
                spare = [j for j in range(a, b) if self.enc[j]["category"] is None]
                v[spare[0] if spare else a] = 1.0
        for i, j in enumerate(m["L"]["hub_rate"]):
            v[j] = m["hub_rate_mean"][i]
        return v

    def standardize(self, v65):
        x = (v65[self.keep] - self.mu) / self.sd
        return np.clip(x, -10, 10).astype(np.float32)

    def hub_keys(self, v65):
        m = self.meta
        out = {}
        for hub, recipe in m["hub_recipes"].items():
            codes = []
            for i, step in enumerate(recipe):
                if step[0] == "q":
                    codes.append(int(np.digitize(v65[m["IDX"][step[1]]], m["edges"][f"{hub}:{i}"])))
                elif step[0] == "cat":
                    a, b = m["L"]["cat"][step[1]]
                    codes.append(int(np.argmax(v65[a:b])))
                else:
                    codes.append(int(v65[m["L"]["email_is_free"]] > 0.5))
            key = 0
            for c, mx in zip(codes, m["maxes"][hub]):
                key = key * (mx + 2) + (c + 1)
            out[hub] = key
        return out

    # ------------------------------------------------------------------ graph placement
    def _hub_size(self, H, h):
        return int(H["indptr"][h + 1] - H["indptr"][h]) + len(H["extra"].get(h, []))

    def place(self, v65):
        """Pick the hub of each type the application joins (smallest sub-hub with its key;
        a brand-new hub if no past application shares the key)."""
        keys = self.hub_keys(v65)
        out = {}
        for hub, H in self.hubs.items():
            cands = H["k2h"].get(keys[hub], [])
            if cands:
                out[hub] = min(cands, key=lambda h: self._hub_size(H, h))
            else:
                out[hub] = -1 - (keys[hub] % 10**9)  # virtual new hub
                H["k2h"].setdefault(keys[hub], [])
        return out, keys

    def _hub_feature(self, H, h, x_new):
        """Hub features = [mean, std, log1p(count)] of members, updated with the new account."""
        d = x_new.shape[0]
        if h >= 0:
            hx = H["x"][h]
            mean, std, c = hx[:d].astype(np.float64), hx[d:2 * d].astype(np.float64), float(np.expm1(hx[-1]))
            s, s2 = mean * c, (std ** 2 + mean ** 2) * c
        else:
            s, s2, c = np.zeros(d), np.zeros(d), 0.0
        for e in H["extra"].get(h, []):
            s, s2, c = s + e, s2 + e ** 2, c + 1
        s, s2, c = s + x_new, s2 + x_new ** 2, c + 1
        mean = s / c
        std = np.sqrt(np.clip(s2 / c - mean ** 2, 0, None))
        return np.concatenate([mean, std, [np.log1p(c)]]).astype(np.float32)

    def _members(self, H, h, rng, k):
        if h < 0:
            pool = np.zeros(0, np.int64)
        else:
            pool = H["members"][H["indptr"][h]:H["indptr"][h + 1]]
        if len(pool) > k:
            pool = rng.choice(pool, k, replace=False)
        return pool

    # ------------------------------------------------------------------ scoring
    def _forward(self, x_new, placement, rng, explain):
        """One sampled 2-hop computation graph around the new application (node 0)."""
        app_rows = [None]           # node 0 = the new application
        app_index = {}
        x_dict, ei = {}, {}
        hub_info = {}
        for hub, H in self.hubs.items():
            h = placement[hub]
            mem = self._members(H, h, rng, self.n_nb - 1)
            ids = []
            for a in mem:
                a = int(a)
                if a not in app_index:
                    app_index[a] = len(app_rows)
                    app_rows.append(a)
                ids.append(app_index[a])
            for e in H["extra"].get(h, [])[-(self.n_nb - 1):]:   # accounts created in the app
                ids.append(len(app_rows))
                app_rows.append(np.asarray(e, np.float32))
            src = torch.tensor([0] + ids, dtype=torch.long)
            ei[("Application", H["fwd"], H["node"])] = torch.stack([src, torch.zeros_like(src)])
            ei[(H["node"], H["rev"], "Application")] = torch.tensor([[0], [0]], dtype=torch.long)
            x_dict[H["node"]] = torch.from_numpy(self._hub_feature(H, h, x_new.astype(np.float64)))[None]
            hub_info[hub] = mem
        xa = np.stack([x_new] + [a if isinstance(a, np.ndarray) else self.x_app[a].astype(np.float32)
                                 for a in app_rows[1:]])
        xa_t = torch.from_numpy(xa).requires_grad_(explain)
        x_dict["Application"] = xa_t
        for et in self.edge_types:
            ei.setdefault(et, torch.zeros((2, 0), dtype=torch.long))
        logits = torch.stack([net(x_dict, ei)[0] for net in self.models])
        return logits, xa_t, hub_info

    def score(self, raw, n_samples=3, explain=True, add_to_graph=False, seed=0):
        v65 = self.encode(raw)
        x_new = self.standardize(v65)
        placement, keys = self.place(v65)
        rng = np.random.default_rng(seed)
        probs, grads = [], np.zeros_like(x_new)
        hub_members = {}
        for _ in range(n_samples):
            with torch.set_grad_enabled(explain):
                logits, xa_t, hub_info = self._forward(x_new, placement, rng, explain)
                probs.append(torch.sigmoid(logits).detach().numpy())
                if explain:
                    logits.mean().backward()
                    grads += xa_t.grad[0].numpy()
            for k, v in hub_info.items():
                hub_members.setdefault(k, set()).update(int(a) for a in v)
        probs = np.array(probs)                      # (samples, seeds)
        score = float(probs.mean())
        res = {"score": score, "per_seed": probs.mean(0).tolist(), "decision": self.decide(score),
               "x": x_new, "v65": v65, "placement": placement}
        if explain:
            contrib = grads / n_samples * x_new       # gradient x input (standardized)
            res["contributions"] = self._group_contrib(contrib)
            res["neighbourhood"] = self._neigh(placement, hub_members)
        if add_to_graph:
            self.add_to_graph(x_new, placement)
        return res

    def score_index(self, i, n_samples=3, seed=0):
        """Score an application that is already in the graph (e.g. a held-out test node)."""
        x = self.x_app[i].astype(np.float32)
        placement = {hub: int(H["local"][i]) for hub, H in self.hubs.items()}
        saved = {}
        for hub, H in self.hubs.items():   # its hub stats already include it: remove once
            h = placement[hub]
            d = x.shape[0]
            hx = H["x"][h].astype(np.float64)
            c = float(np.expm1(hx[-1]))
            mean, std = hx[:d], hx[d:2 * d]
            s, s2 = mean * c - x, (std ** 2 + mean ** 2) * c - x.astype(np.float64) ** 2
            c2 = max(c - 1, 1e-9)
            m2 = s / c2
            saved[hub] = H["x"][h].copy()
            H["x"][h] = np.concatenate([m2, np.sqrt(np.clip(s2 / c2 - m2 ** 2, 0, None)),
                                        [np.log1p(c - 1)]]).astype(np.float32)
        try:
            rng = np.random.default_rng(seed)
            probs, members = [], {}
            for _ in range(n_samples):
                with torch.no_grad():
                    logits, _, info = self._forward(x, placement, rng, False)
                probs.append(torch.sigmoid(logits).numpy())
                for k, v in info.items():
                    members.setdefault(k, set()).update(int(a) for a in v if int(a) != i)
        finally:
            for hub, H in self.hubs.items():
                H["x"][placement[hub]] = saved[hub]
        score = float(np.mean(probs))
        return {"score": score, "decision": self.decide(score), "placement": placement,
                "neighbourhood": self._neigh(placement, members), "label": int(self.y[i]),
                "split": int(self.split[i])}

    def decide(self, score):
        if score >= self.th["reject"]:
            return "REJECT"
        if score >= self.th["review"]:
            return "REVIEW"
        return "APPROVE"

    def _group_contrib(self, contrib):
        agg = {}
        for name, c in zip(self.feature_names, contrib):
            base = name.split("=")[0].replace("missing: ", "")
            agg[base] = agg.get(base, 0.0) + float(c)
        return sorted(agg.items(), key=lambda kv: -abs(kv[1]))

    def _neigh(self, placement, hub_members):
        out = {}
        for hub, H in self.hubs.items():
            h = placement[hub]
            if h >= 0:
                allm = H["members"][H["indptr"][h]:H["indptr"][h + 1]]
                lab = self.y[allm]
                out[hub] = {"hub_id": int(h), "size": int(len(allm)) + len(H["extra"].get(h, [])),
                            "past_fraud": int(lab.sum()), "past_total": int(len(allm)),
                            "sampled": sorted(hub_members.get(hub, []))}
            else:
                out[hub] = {"hub_id": None, "size": len(H["extra"].get(h, [])), "past_fraud": 0,
                            "past_total": 0, "sampled": []}
        return out

    def add_to_graph(self, x_new, placement):
        """A created account becomes a member of its hubs, so later sign-ups that share
        a device / email pattern / zip / behaviour see it (graph grows during the demo)."""
        for hub, H in self.hubs.items():
            H["extra"].setdefault(placement[hub], []).append(x_new.astype(np.float64))
