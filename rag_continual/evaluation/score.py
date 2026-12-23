"""Chấm một lần sinh: lời gọi đầu tiên tới họ API của mẫu có hợp lệ ở phiên bản môi trường không."""
from common import families, mappings
from evaluation.api_match import bind, family_apis, find_calls, first_block


def gold(truth, mapping_id, version):
    """Nhãn chuẩn lấy từ toàn bộ migration_evolution: replacement / deprecated / both / None."""
    return truth.advice(mapping_id, version)


def calls_in_completion(row, gen, apis):
    """Lời gọi trong phần sinh ra. Phải ghép lại đầu dòng (`x = np.`) vì model chỉ viết tiếp `prod(shape)`."""
    lead = row["site"][row["site"].rfind("\n") + 1:]
    lead = lead[-200:]
    return [(api, args) for api, end, args in find_calls(lead + first_block(gen), row["lib"], apis, row["alias"])
            if end > len(lead)]


def judge(truth, row, version, gen):
    """outcome: correct | outdated (gọi API cũ đáng ra phải thay) | premature (gọi API mới chưa tồn tại/đã gỡ) | none."""
    fam = (row["lib"], mappings()[row["mapping_id"]]["seed"]["replacement_api"])
    deps, rep = family_apis(fam)
    calls = calls_in_completion(row, gen, deps + [rep])
    if not calls:
        return dict(outcome="none", api=None, args_ok=None)
    api, args = calls[0]
    mid = row["mapping_id"] if api == rep else next(
        i for i in families()[fam] if mappings()[i]["seed"]["deprecated_api"] == api)
    adv = truth.advice(mid, version)
    if api == rep:
        outcome = "correct" if adv in ("replacement", "both") else "premature"
    else:
        outcome = "correct" if adv in ("deprecated", "both") else "outdated"
    st = truth.state(mid, version) or {}
    return dict(outcome=outcome, api=api, args_ok=bind(args, st.get(api, {}).get("signatures")))
