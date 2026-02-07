import os
import json
import argparse
from typing import Any, Dict, List

from datasets import load_from_disk


# =========================
# Utility
# =========================

def _norm_text(s: Any) -> str:
    if s is None:
        return ""
    return str(s)


def _as_list_of_dicts(x: Any) -> List[Dict[str, Any]]:
    if x is None:
        return []

    if isinstance(x, list):
        if len(x) == 0:
            return []
        if isinstance(x[0], dict):
            return x
        return []

    if isinstance(x, dict):
        keys = list(x.keys())
        if not keys:
            return []
        first = x[keys[0]]
        if not isinstance(first, list):
            return []
        n = len(first)
        return [
            {k: (x[k][i] if i < len(x[k]) else None) for k in keys}
            for i in range(n)
        ]

    return []


def _uniq(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# =========================
# Answer / Evidence / Unanswerable 収集
# （このコードでは unanswerable==True は除外するので最終的に全て False になる想定）
# =========================

def _collect_answer_evidence_unanswerable(answers_field: Any) -> Dict[str, Any]:
    ann_list = _as_list_of_dicts(answers_field)

    free_forms: List[str] = []
    evidences: List[str] = []
    unanswerable_any = False

    for ann in ann_list:
        ans = ann.get("answer", {}) or {}
        if not isinstance(ans, dict):
            continue

        if bool(ans.get("unanswerable", False)):
            unanswerable_any = True

        ffa = _norm_text(ans.get("free_form_answer", "")).strip()
        if ffa:
            free_forms.append(ffa)

        ev_list = ans.get("evidence", []) or []
        if isinstance(ev_list, list):
            for ev in ev_list:
                evs = _norm_text(ev).strip()
                if evs:
                    evidences.append(evs)

    free_forms = _uniq(free_forms)
    evidences = _uniq(evidences)

    return {
        "answers": free_forms,
        "evidence": evidences,
        "unanswerable": unanswerable_any,
    }


# =========================
# FLOAT SELECTED 判定
# =========================

def _contains_float_selected(text_list: List[str]) -> bool:
    for t in text_list:
        if "FLOAT SELECTED" in t:
            return True
    return False


# =========================
# ctxs 作成
# =========================

def _build_ctxs(full_text_any, evidence_list):
    full_text = _as_list_of_dicts(full_text_any)

    ctxs = []
    for sec in full_text:
        title = _norm_text(sec.get("section_name", "")).strip()
        paras = sec.get("paragraphs", []) or []

        for p in paras:
            text = _norm_text(p).strip()
            if not text:
                continue

            hasanswer = any(ev in text for ev in evidence_list)

            ctxs.append(
                {
                    "title": title,
                    "text": text,
                    "hasanswer": hasanswer,
                }
            )

    return ctxs


# =========================
# Split処理
# =========================

def process_split(ds_dir, split_label, f_main, f_bad, stats):

    ds = load_from_disk(ds_dir)

    for paper in ds:
        full_text_any = paper.get("full_text")
        qas_any = paper.get("qas")
        qas = _as_list_of_dicts(qas_any)

        for qa in qas:
            stats["total"] += 1

            q_id = _norm_text(qa.get("question_id"))
            question = _norm_text(qa.get("question"))

            aeu = _collect_answer_evidence_unanswerable(qa.get("answers"))
            answers = aeu["answers"]
            evidence = aeu["evidence"]
            unanswerable = bool(aeu["unanswerable"])

            # =========================
            # unanswerable は除外（このコードでは残さない）
            # =========================
            if unanswerable:
                stats["filtered_unanswerable"] += 1
                continue

            # =========================
            # FLOAT SELECTED フィルタ
            # =========================
            if _contains_float_selected(answers) or _contains_float_selected(evidence):
                stats["filtered_float_selected"] += 1
                continue

            # answers & evidence 両方空 → skip
            if not answers and not evidence:
                stats["skipped_empty"] += 1
                continue

            ctxs = _build_ctxs(full_text_any, evidence)

            has_only_evidence = (not answers) and bool(evidence)

            item = {
                "q_id": q_id,
                "question": question,
                "answers": answers,
                "evidence": evidence,
                "unanswerable": False,           
                "hasOnlyEvidence": has_only_evidence,
                "ctxs": ctxs,
            }

            if has_only_evidence:
                f_bad.write(json.dumps(item, ensure_ascii=False) + "\n")
                stats["noanswer_ev"] += 1
            else:
                f_main.write(json.dumps(item, ensure_ascii=False) + "\n")
                stats["main"] += 1


# =========================
# Main
# =========================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--qasper_saved_dir", default="./qasper_saved")
    parser.add_argument("--out_main", default="./out_only_answerable/qasper_hasanswer.jsonl")
    parser.add_argument(
        "--out_noanswer_ev",
        default="./out_only_answerable/qasper_hasOnlyEvidence.jsonl",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_main), exist_ok=True)

    splits = [
        ("train", "train"),
        ("validation", "dev"),
        ("test", "test"),
    ]

    stats = {
        "total": 0,
        "main": 0,
        "noanswer_ev": 0,
        "skipped_empty": 0,
        "filtered_float_selected": 0,
        "filtered_unanswerable": 0,
    }

    with open(args.out_main, "w", encoding="utf-8") as f_main, open(
        args.out_noanswer_ev, "w", encoding="utf-8"
    ) as f_bad:

        for folder, label in splits:
            path = os.path.join(args.qasper_saved_dir, folder)
            if not os.path.isdir(path):
                continue

            print(f"[load] {label}")
            process_split(path, label, f_main, f_bad, stats)

    print("\n=== Done ===")
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
