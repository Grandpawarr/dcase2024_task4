#!/usr/bin/env python3
"""Judge a training run from its log + exp dir; diagnose symptoms; render a report.

Usage:
    python analyze_run.py runLogs/20260701_170455.log [--parent 1.177] [--exp-dir ...]
    python analyze_run.py --selftest

Output of `analyze`: {status, crash_reason, recoverable, objective, metrics,
per_class, weakest_classes, val_curve_stats, verdict, delta}.

Also exports (used by loop.py):
    diagnose(entry, parent, trailing) -> [(FLAG, evidence, [prescriptions])]
    render_report(entry, entries)     -> zh-TW markdown, one per finished run

Design notes: the 10MB log is 99% progress bars; we read it only for (a) how
the run died, (b) the final printed metric table, (c) EarlyStopping's
"improved" lines (an improvement *envelope* — no per-epoch stamps, so a
late-declining overfit is NOT detectable from it; see STRATEGY 盲區).
Scores use the *sed_scores_eval* backend only — the psds_eval / sed_eval
backends read 0.0 here (known bugs) and must never be trusted.
"""
import argparse
import json
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

T_PSDS1 = "test/teacher/psds1/sed_scores_eval"
T_MPAUC = "test/teacher/segment_mpauc/sed_scores_eval"
S_PSDS1 = "test/student/psds1/sed_scores_eval"
S_MPAUC = "test/student/segment_mpauc/sed_scores_eval"
OBJ_KEYS = (T_PSDS1, T_MPAUC)

# Ordered: first match is the diagnosis. recoverable=True means training
# finished and only eval crashed -> re-run test from ckpt to reclaim the score.
FATAL = [
    (r"OutOfMemoryError|CUDA out of memory", "oom", "train_crashed", False),
    (r"PSDSEvalError", "psds_eval_columns", "eval_crashed", True),
    (r"unsupported ScalarType BFloat16", "bfloat16_cast", "eval_crashed", True),
    (r"Traceback \(most recent call last\)", "exception", "crashed", False),
]

# crash_reason -> prescriptions(症狀→處方的 crash 分冊;完整版見 STRATEGY.md)
CRASH_RX = {
    "oom": [
        "[Tier 0] batch_size 減半 + accumulate_grad×2(等效 batch 不變,先保能跑完)",
        "[Tier 0] PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True(碎片化時免費救回數 GB)",
        "[Tier 0] 檢查多尺度 mel 分支的峰值記憶體 / 縮短 crop 長度",
    ],
    "bfloat16_cast": [
        "[Tier 0] eval 路徑把 tensor `.float()` 後再轉 numpy(修一次永久有效)",
        "[Tier 0] 修好並 commit 後:`python loop.py reclaim <id>`(若 ckpt 尚在)",
    ],
    "psds_eval_columns": [
        "[Tier 0] 對齊 detection dataframe 欄位 ['filename','onset','offset','event_label']",
        "[Tier 0] 修好並 commit 後:`python loop.py reclaim <id>`(若 ckpt 尚在)",
    ],
    "exception": ["[Tier 0] 讀 log tail 的 traceback 找根因,修好 + fast_dev_run 驗證"],
    None: [
        "[Tier 0] log 戛然而止:查 dmesg(OOM-killer)/ nvidia-smi / 是否手動中斷",
        "[Tier 0] 若 ckpt 尚在,可 reclaim 撿 best-so-far 分數(視為下界)",
    ],
}


# ---------- parsing (pure) ----------
def clean(raw: str) -> str:
    return ANSI.sub("", raw.replace("\r", "\n"))


def parse_metrics(text: str) -> dict:
    """Every `test/.../<float>` line from the printed table; keep only the
    trustworthy sed_scores_eval backend. Last value wins."""
    out = {}
    for key, val in re.findall(r"(test/[\w/]+)\s+([0-9]+\.[0-9]+(?:e[-+]?\d+)?)", text):
        if key.endswith("/sed_scores_eval"):
            out[key] = float(val)
    return out


def objective(metrics: dict):
    if all(k in metrics for k in OBJ_KEYS):
        return round(sum(metrics[k] for k in OBJ_KEYS), 6)
    return None


def student_objective(metrics: dict):
    ks = (S_PSDS1, S_MPAUC)
    if all(k in metrics for k in ks):
        return round(sum(metrics[k] for k in ks), 6)
    return None


def classify(text: str, obj) -> tuple:
    if obj is not None:
        return "completed", None, True
    for pat, reason, status, recov in FATAL:
        if re.search(pat, text):
            return status, reason, recov
    return "unknown", None, False  # killed / OOM-killed / still running


def find_exp_dir(text: str):
    m = re.search(r"experiment dir:\s*(\S+)", text) or re.search(
        r"saved to:\s*(\S+?)/metrics_test", text
    )
    return m.group(1) if m else None


def parse_val_progress(text: str) -> dict:
    """Convergence evidence from EarlyStopping's verbose lines.
    This is an improvement ENVELOPE (only new-best events, no epoch stamps),
    so we use *position in the log* as a rough time axis. Cannot see declines."""
    imps = list(re.finditer(r"val/obj_metric improved by ([0-9.]+)", text))
    bests = re.findall(r"New best score:\s*([0-9.]+)", text)
    epochs = [int(e) for e in re.findall(r"Epoch (\d+)", text)]
    if not imps:
        return {}
    return {
        "n_improvements": len(imps),
        "best_val": float(bests[-1]) if bests else None,
        "last_improve_pos": round(imps[-1].start() / max(len(text), 1), 3),
        "max_epoch": max(epochs) if epochs else None,
        "early_stopped": bool(re.search(r"did not improve in the last", text)),
    }


def parse_per_class(exp_dir: Path) -> dict:
    """metrics_test/maestro_perclass_mpauc.txt -> {class:{student,teacher}}.
    MAESTRO classes only — DESED has no trustworthy per-class dump(sed_eval
    txt 全 0);known blind spot, see STRATEGY."""
    f = exp_dir / "metrics_test" / "maestro_perclass_mpauc.txt"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        toks = line.split()
        if len(toks) >= 3 and _is_float(toks[-1]) and _is_float(toks[-2]):
            out[" ".join(toks[:-2])] = {"student": float(toks[-2]), "teacher": float(toks[-1])}
    return out


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def verdict(obj, parent, margin):
    if obj is None or parent is None:
        return None, None
    delta = round(obj - parent, 6)
    if delta > margin:
        return "improved", delta
    if delta < -margin:
        return "regressed", delta
    return "noise", delta


# ---------- diagnosis (pure) ----------
def _curve_flags(vs: dict) -> list:
    F = []
    if not vs:
        return F
    # ponytail: thresholds are first-guess heuristics — tune when they misfire
    if vs["n_improvements"] >= 3 and vs["last_improve_pos"] > 0.85:
        F.append(("STILL_RISING",
                  f"val 到 log 後段({vs['last_improve_pos']:.0%} 處)仍創新高(best_val={vs['best_val']})",
                  ["[Tier 2/低風險] 拉長訓練 epochs 或放緩 lr decay(最便宜的一手)"]))
    if vs["n_improvements"] >= 3 and vs["last_improve_pos"] < 0.5 and not vs["early_stopped"]:
        F.append(("PLATEAU_LONG",
                  f"最後一次 val 改善發生在 log 前半({vs['last_improve_pos']:.0%} 處),後半零改善",
                  ["[Tier 2] early-stop patience 收緊,把省下的 GPU-天挪給下一個假設",
                   "[Tier 2] lr schedule 在 plateau 處再 decay 一段"]))
    return F


def trailing_bad(entries) -> int:
    """連續 noise/regressed 計數(反漂移規則的輸入)。"""
    n = 0
    for e in reversed([x for x in entries if x.get("verdict") in ("improved", "noise", "regressed")]):
        if e["verdict"] == "improved":
            break
        n += 1
    return n


def diagnose(entry: dict, parent: dict = None, trailing: int = 0) -> list:
    """機械可測的症狀旗標 -> [(FLAG, 證據, [處方])]。最終判斷仍屬讀報告的人/LLM。"""
    F = []
    if entry.get("status") != "completed":
        rx = list(CRASH_RX.get(entry.get("crash_reason"), CRASH_RX[None]))
        F.append(("CRASH", f"{entry.get('status')} ({entry.get('crash_reason') or '無 traceback'})"
                  + (";訓練完成、僅 eval 崩 → 分數可撿回" if entry.get("recoverable") else ""), rx))
        return F  # crash 之下其他診斷無意義

    m = entry.get("metrics") or {}
    t_obj, s_obj = entry.get("objective"), student_objective(m)
    if t_obj and s_obj and s_obj - t_obj > 0.01:
        F.append(("TEACHER_LAGS", f"student obj {s_obj:.4f} > teacher {t_obj:.4f}(+{s_obj - t_obj:.4f})",
                  ["[Tier 2] 調 EMA factor(teacher 沒吃到 student 的進步)",
                   "[Tier 1/免費] 投稿/比較時改選 student 這支"]))

    pm = (parent or {}).get("metrics") or {}
    if all(k in m for k in OBJ_KEYS) and all(k in pm for k in OBJ_KEYS):
        d1, d2 = m[T_PSDS1] - pm[T_PSDS1], m[T_MPAUC] - pm[T_MPAUC]
        if (d1 > 0.01 and d2 < -0.01) or (d1 < -0.01 and d2 > 0.01):
            F.append(("LEG_TRADEOFF", f"兩腿反向:Δpsds1 {d1:+.4f} vs Δmpauc {d2:+.4f}",
                      ["改動偏袒單一資料域(DESED 定位 vs MAESTRO 排序)— 檢查 loss/資料權重再平衡",
                       "若淨值為正,考慮縮小改動幅度保住另一腿"]))

    pc, ppc = entry.get("per_class") or {}, (parent or {}).get("per_class") or {}
    drops = {c: round(pc[c]["teacher"] - ppc[c]["teacher"], 3)
             for c in pc if c in ppc and pc[c]["teacher"] - ppc[c]["teacher"] < -0.10}
    if drops:
        F.append(("CLASS_COLLAPSE", f"相對 parent 崩掉的類:{drops}",
                  ["總分可能靠多數類撐住 — 依 STRATEGY 關卡3,此結果降級處理",
                   "[Tier 1] 對崩掉的類做針對性檢查(該類樣本是否被改動影響)"]))

    F += _curve_flags(entry.get("val_curve_stats") or {})

    if trailing >= 3:
        F.append(("ANTIDRIFT", f"連續 {trailing} 次 noise/regressed — 觸發反漂移規則",
                  ["[強制] revert 回 best branch,換一個軸再試(STRATEGY 反漂移)"]))
    elif trailing == 2:
        F.append(("ANTIDRIFT_WARN", "已連續 2 次無進展 — 再一次就必須回滾換軸",
                  ["下一個實驗選保守、高把握的假設"]))
    return F


# ---------- report (zh-TW markdown) ----------
_ROWS = [("psds1", "psds1(定位腿)"), ("segment_mpauc", "mpauc(排序腿)"),
         ("psds2", "psds2(參考)"), ("intersection_f1_macro_thres05", "intersection_f1"),
         ("collar_f1_macro_thres05", "collar_f1(嚴格邊界)"),
         ("segment_f1_macro_thresopt", "segment_f1")]


def _f(x, n=4):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else "—"


def render_report(entry: dict, entries: list) -> str:
    parent = next((e for e in entries if e["id"] == entry.get("parent")), None)
    flags = diagnose(entry, parent, trailing_bad(entries))
    m = entry.get("metrics") or {}
    pm = (parent or {}).get("metrics") or {}
    L = [f"# {entry['id']} 執行報告",
         f"> 自動產出(`python loop.py report {entry['id']}` 可重生成)。**第五節由決策者填寫。**", ""]

    L += ["## 一、這次做了什麼(plan)",
          f"- parent:{entry.get('parent') or '—'} / branch:`{entry.get('branch') or '—'}`",
          f"- 唯一變數:{entry.get('one_variable') or '—'}",
          f"- 假設:{entry.get('hypothesis') or '—'}",
          f"- 預測(跑前寫下):{entry.get('prediction') or '—'}", ""]

    L += ["## 二、結果如何"]
    if entry.get("status") != "completed":
        rec = ("✅ 訓練完成、僅 eval 崩 — 修死因後 `python loop.py reclaim " + entry["id"] + "`"
               if entry.get("recoverable") else "❌ 訓練中途死亡")
        L += [f"- 狀態:**{entry['status']}**(死因:{entry.get('crash_reason') or '無 traceback'})",
              f"- 可撿回:{rec}",
              f"- log:`{entry.get('log')}` / exp_dir:`{entry.get('exp_dir') or '—'}`", ""]
    else:
        pd = (f"(Δ {entry['delta']:+.4f} → **{entry['verdict']}**)"
              if entry.get("delta") is not None else "(無可比較的 parent — 此為基準)")
        L += [f"- 狀態:completed / objective(teacher)= **{_f(entry.get('objective'))}** {pd}",
              f"- log:`{entry.get('log')}` / exp_dir:`{entry.get('exp_dir')}`", "",
              "| 指標(sed_scores_eval) | teacher | student | Δteacher vs parent |",
              "|---|---|---|---|"]
        for key, label in _ROWS:
            t = m.get(f"test/teacher/{key}/sed_scores_eval")
            s = m.get(f"test/student/{key}/sed_scores_eval")
            p = pm.get(f"test/teacher/{key}/sed_scores_eval")
            d = f"{t - p:+.4f}" if isinstance(t, float) and isinstance(p, float) else "—"
            L.append(f"| {label} | {_f(t)} | {_f(s)} | {d} |")
        so = student_objective(m)
        dobj = f"{entry['delta']:+.4f}" if entry.get("delta") is not None else "—"
        L.append(f"| **objective** | **{_f(entry.get('objective'))}** | {_f(so)} | {dobj} |")
        t1, t2 = m.get(T_PSDS1), m.get("test/teacher/psds2/sed_scores_eval")
        if t1 and t2:
            L.append(f"\n- 定位比 psds1/psds2 = **{t1 / t2:.3f}**(嚴格時間定位 vs 寬鬆;跨 run 比較用)")
        vs = entry.get("val_curve_stats") or {}
        if vs:
            L.append(f"- 收斂:val 改善 {vs['n_improvements']} 次,best_val={vs['best_val']},"
                     f"最後一次改善在 log {vs['last_improve_pos']:.0%} 處"
                     f"{',patience 耗盡提早停止' if vs.get('early_stopped') else ''}"
                     f"(⚠ 只有改善包絡,看不到回落型過擬合 — 見 STRATEGY 盲區)")
        L.append("")

    L += ["## 三、診斷(自動旗標)"]
    L += [f"- **{f0}** — {ev}" for f0, ev, _ in flags] or ["- 無異常旗標"]
    pc = entry.get("per_class") or {}
    if pc:
        ppc = (parent or {}).get("per_class") or {}
        L += ["", "最弱 5 類(MAESTRO teacher mpAUC;DESED 無 per-class 輸出 = 盲區):",
              "| class | teacher | student | Δ vs parent |", "|---|---|---|---|"]
        for c, v in sorted(pc.items(), key=lambda kv: kv[1]["teacher"])[:5]:
            d = f"{v['teacher'] - ppc[c]['teacher']:+.3f}" if c in ppc else "—"
            L.append(f"| {c} | {v['teacher']:.3f} | {v['student']:.3f} | {d} |")
    L.append("")

    L += ["## 四、下一步候選(playbook 觸發;決策者擇一,一次只改一個變數)"]
    cands, seen = [], set()
    for _, _, rx in flags:
        for r in rx:
            if r not in seen:
                seen.add(r)
                cands.append(r)
    if entry.get("status") == "completed" and pc:
        worst = min(pc.items(), key=lambda kv: kv[1]["teacher"])
        cands.append(f"[Tier 1] 最弱類 `{worst[0]}`(teacher {worst[1]['teacher']:.3f})的針對性處置:"
                     "loss 加權 / 同類 mixup / 檢查標註域差")
    if len(cands) < 2:
        cands.append("[Tier 2] 對 best 同軸再推進一步(照 STRATEGY 的 期望增益/(風險×成本) 排序)")
    L += [f"{i}. {c}" for i, c in enumerate(cands[:7], 1)]
    L += ["", "> 決定後:先寫 `planned` ledger entry(hypothesis+prediction)→ commit → `python loop.py launch`", ""]

    L += ["## 五、決策(由決策者填寫)",
          "- 預測命中?:(待填:HIT / MISS / 部分 — 對照第一節的預測與第二節的實際)",
          "- outcome(一句話,寫回 ledger 的 outcome 欄):(待填)",
          "- 下一實驗 one_variable / hypothesis / prediction:(待填)", ""]
    return "\n".join(L)


# ---------- top-level ----------
def analyze(log_path: Path, exp_dir, parent, margin) -> dict:
    text = clean(log_path.read_bytes().decode("utf-8", "replace"))
    metrics = parse_metrics(text)
    obj = objective(metrics)
    status, reason, recov = classify(text, obj)

    root = log_path.resolve().parent.parent  # runLogs/<log> lives in the recipe root
    if not exp_dir:
        exp_dir = find_exp_dir(text)  # printed by training relative to the recipe root
    per_class = {}
    if exp_dir:
        p = Path(exp_dir)
        p = p if p.is_absolute() else (root / p).resolve()
        if p.exists():
            per_class = parse_per_class(p)
        try:
            exp_dir = str(p.relative_to(root))  # keep the ledger recipe-relative
        except ValueError:
            exp_dir = str(p)
    weakest = sorted(per_class.items(), key=lambda kv: kv[1]["teacher"])[:5]

    v, delta = verdict(obj, parent, margin)
    return {
        "log": str(log_path),
        "exp_dir": str(exp_dir) if exp_dir else None,
        "status": status,
        "crash_reason": reason,
        "recoverable": recov,
        "objective": obj,
        "metrics": metrics,
        "per_class": per_class,
        "weakest_classes": [{"class": c, **mm} for c, mm in weakest],
        "val_curve_stats": parse_val_progress(text),
        "verdict": v,
        "delta": delta,
    }


def _selftest():
    good = (
        " test/teacher/psds1/sed_scores_eval   0.4942\n"
        " test/teacher/segment_mpauc/sed_scores_eval  0.6829\n"
        " test/student/psds1/sed_scores_eval   0.4932\n"
        " test/student/segment_mpauc/sed_scores_eval  0.6913\n"
        " test/teacher/psds1/psds_eval   0.0\n"
    )
    m = parse_metrics(good)
    assert objective(m) == 1.1771
    assert student_objective(m) == 1.1845
    assert "test/teacher/psds1/psds_eval" not in m  # 壞 backend 直接不收
    assert classify(good, 1.1771)[0] == "completed"

    assert classify("torch.OutOfMemoryError: CUDA out of memory", None) == ("train_crashed", "oom", False)
    assert classify("psds_eval.psds.PSDSEvalError: x", None) == ("eval_crashed", "psds_eval_columns", True)

    assert verdict(1.20, 1.177, 0.01) == ("improved", 0.023)
    assert verdict(1.179, 1.177, 0.01)[0] == "noise"
    assert verdict(None, 1.177, 0.01) == (None, None)

    # val 改善包絡
    txt = ("Epoch 10: x\nMetric val/obj_metric improved by 0.02 >= min_delta = 0.0. New best score: 0.90\n"
           + "pad" * 200
           + "\nMetric val/obj_metric improved by 0.01 >= min_delta = 0.0. New best score: 0.95\n"
           + "Metric val/obj_metric improved by 0.01 >= min_delta = 0.0. New best score: 0.99\nEpoch 199: y\n")
    vs = parse_val_progress(txt)
    assert vs["n_improvements"] == 3 and vs["best_val"] == 0.99 and vs["max_epoch"] == 199
    assert _curve_flags({"n_improvements": 5, "best_val": 1.0, "last_improve_pos": 0.95,
                         "early_stopped": False, "max_epoch": 199})[0][0] == "STILL_RISING"
    assert _curve_flags({"n_improvements": 5, "best_val": 1.0, "last_improve_pos": 0.3,
                         "early_stopped": False, "max_epoch": 199})[0][0] == "PLATEAU_LONG"
    assert _curve_flags({"n_improvements": 5, "best_val": 1.0, "last_improve_pos": 0.3,
                         "early_stopped": True, "max_epoch": 199}) == []

    # diagnose
    comp = {"id": "exp-009", "status": "completed", "objective": 1.10,
            "metrics": {T_PSDS1: 0.45, T_MPAUC: 0.65, S_PSDS1: 0.48, S_MPAUC: 0.68},
            "per_class": {"car": {"teacher": 0.5, "student": 0.5}}}
    par = {"id": "exp-007", "metrics": {T_PSDS1: 0.42, T_MPAUC: 0.67},
           "per_class": {"car": {"teacher": 0.65, "student": 0.6}}, "verdict": None}
    names = [f0 for f0, _, _ in diagnose(comp, par)]
    assert "TEACHER_LAGS" in names and "LEG_TRADEOFF" in names and "CLASS_COLLAPSE" in names
    crash = {"id": "exp-008", "status": "eval_crashed", "crash_reason": "bfloat16_cast", "recoverable": True}
    assert diagnose(crash)[0][0] == "CRASH"

    hist = [{"verdict": "improved"}, {"verdict": "noise"}, {"verdict": "regressed"}]
    assert trailing_bad(hist) == 2
    assert trailing_bad(hist + [{"verdict": "noise"}]) == 3
    assert [f0 for f0, _, _ in diagnose(comp, par, 3)][-1] == "ANTIDRIFT"

    # report
    rpt = render_report(dict(comp, parent="exp-007", delta=0.02, verdict="improved",
                             one_variable="x", hypothesis="h", prediction="p"), [par, comp])
    for sec in ("## 一、", "## 二、", "## 三、", "## 四、", "## 五、", "TEACHER_LAGS"):
        assert sec in rpt, sec
    rpt2 = render_report(crash, [crash])
    assert "reclaim" in rpt2 and "eval_crashed" in rpt2
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", nargs="?")
    ap.add_argument("--exp-dir")
    ap.add_argument("--parent", type=float)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.log:
        ap.error("log is required (or --selftest)")
    print(json.dumps(analyze(Path(args.log), args.exp_dir, args.parent, args.margin),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
