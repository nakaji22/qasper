import os
import json
import argparse
from typing import Any, Dict, List

from datasets import load_from_disk


def _norm_text(s: Any) -> str:
    if s is None:
        return ""
    return str(s)


def _as_list_of_dicts(x: Any) -> List[Dict[str, Any]]:
    """
    HF datasets の入れ子が
    - list[dict] の場合はそのまま返す
    - dict[str, list]（列→配列）の場合は zip して list[dict] に直す
    """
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
        first = x.get(keys[0], None)
        if not isinstance(first, list):
            return []
        n = len(first)
        out: List[Dict[str, Any]] = []
        for i in range(n):
            out.append({k: (x[k][i] if isinstance(x.get(k), list) and i < len(x[k]) else None) for k in keys})
        return out

    return []


def _uniq(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _contains_float_selected(text_list: List[str]) -> bool:
    for t in text_list:
        if "FLOAT SELECTED" in t:
            return True
    return False


def _collect_answer_evidence_unanswerable(answers_field: Any) -> Dict[str, Any]:
    """
    qa["answers"] を走査し、
    - free_form_answer (非空) を answers に
    - evidence (非空) を evidence に
    - unanswerable は「どれか1つでも True があれば True」として集約
    """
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

    return {
        "answers": _uniq(free_forms),
        "evidence": _uniq(evidences),
        "unanswerable": unanswerable_any,
    }


def _build_ctxs_from_full_text(full_text_any: Any, evidence_list_for_matching: List[str]) -> List[Dict[str, Any]]:
    """
    ctxs: [{"title": section_name, "text": paragraph, "hasanswer": bool}, ...]
    hasanswer: evidence の任意要素が text に含まれたら True
    """
    full_text = _as_list_of_dicts(full_text_any)
    evs = [e for e in (evidence_list_for_matching or []) if e]

    ctxs: List[Dict[str, Any]] = []
    for sec in full_text:
        title = _norm_text(sec.get("section_name", "")).strip()
        paras = sec.get("paragraphs", []) or []

        if not isinstance(paras, list):
            continue

        for p in paras:
            text = _norm_text(p).strip()
            if not text:
                continue

            hasanswer = False
            if evs:
                for ev in evs:
                    if ev in text:
                        hasanswer = True
                        break

            ctxs.append({"title": title, "text": text, "hasanswer": hasanswer})

    return ctxs


def process_split(ds_dir: str, f_main, f_bad, stats: Dict[str, int]) -> None:
    ds = load_from_disk(ds_dir)

    for paper in ds:
        full_text_any = paper.get("full_text")
        qas = _as_list_of_dicts(paper.get("qas"))

        for qa in qas:
            stats["total_questions"] += 1

            q_id = _norm_text(qa.get("question_id", "")).strip()
            question = _norm_text(qa.get("question", "")).strip()

            aeu = _collect_answer_evidence_unanswerable(qa.get("answers", []))
            answers = aeu["answers"]
            evidence = aeu["evidence"]
            unanswerable = bool(aeu["unanswerable"])

            # FLOAT SELECTED フィルタ（answer/evidence に含まれるときだけ除外）
            if _contains_float_selected(answers) or _contains_float_selected(evidence):
                stats["filtered_float_selected"] += 1
                continue

            # unanswerable == True は両ファイルに必ず追加（空でも）
            if unanswerable:
                # hasanswer は全部 false にしたい -> evidenceでマッチングしない
                ctxs = _build_ctxs_from_full_text(full_text_any, evidence_list_for_matching=[])

                item = {
                    "q_id": q_id,
                    "question": question,
                    "answers": answers,
                    "evidence": evidence,
                    "ctxs": ctxs,

                    # トップ階層に追加（ctxs内ではない）
                    "unanswerable": True,
                    "hasOnlyEvidence": False,
                }

                line = json.dumps(item, ensure_ascii=False) + "\n"
                f_main.write(line)
                f_bad.write(line)

                stats["written_unanswerable_both"] += 1
                continue

            # unanswerable == False の通常ケース
            has_answer = len(answers) > 0
            has_evidence = len(evidence) > 0

            # answers & evidence 両方空ならスキップ
            if (not has_answer) and (not has_evidence):
                stats["skipped_empty_non_unanswerable"] += 1
                continue

            ctxs = _build_ctxs_from_full_text(full_text_any, evidence_list_for_matching=evidence)

            item = {
                "q_id": q_id,
                "question": question,
                "answers": answers,
                "evidence": evidence,
                "unanswerable": False,
                "hasOnlyEvidence": (not has_answer) and has_evidence,
                "ctxs": ctxs,
            }

            if has_answer:
                f_main.write(json.dumps(item, ensure_ascii=False) + "\n")
                stats["written_main_answer"] += 1
            else:
                f_bad.write(json.dumps(item, ensure_ascii=False) + "\n")
                stats["written_only_evidence"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qasper_saved_dir", default="./qasper_saved")
    parser.add_argument("--out_main", default="./out_with_unanswerable/qasper_hasanswer.jsonl")
    parser.add_argument("--out_noanswer_ev", default="./out_with_unanswerable/qasper_hasOnlyEvidence.jsonl")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_main) or ".", exist_ok=True)

    splits = ["train", "validation", "test"]

    stats = {
        "total_questions": 0,
        "written_main_answer": 0,
        "written_only_evidence": 0,
        "written_unanswerable_both": 0,
        "skipped_empty_non_unanswerable": 0,
        "filtered_float_selected": 0,
        "missing_split_dirs": 0,
    }

    with open(args.out_main, "w", encoding="utf-8") as f_main, open(
        args.out_noanswer_ev, "w", encoding="utf-8"
    ) as f_bad:

        for folder in splits:
            path = os.path.join(args.qasper_saved_dir, folder)
            if not os.path.isdir(path):
                print(f"[skip] not found: {path}")
                stats["missing_split_dirs"] += 1
                continue

            print(f"[load] {folder}: {path}")
            process_split(path, f_main, f_bad, stats)

    print("\n=== Done ===")
    print("out_main:", args.out_main)
    print("out_noanswer_ev:", args.out_noanswer_ev)
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
