"""Download, align, and cache ESM-2 150M features for 12 diverse ProteinGym DMS benchmarks."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from protforge.config import configure_local_hf_cache  # noqa: E402
from protforge.io.sequence import Mutation, format_mutations, parse_mutation_string  # noqa: E402
from protforge.io.structure import (  # noqa: E402
    ProteinStructure,
    fetch_alphafold_structure,
    load_structure,
)
from protforge.models.plm import ESM2Scorer  # noqa: E402

DATA12_DIR = Path(__file__).resolve().parent / "data12"
RAW12_DIR = Path(__file__).resolve().parent / "raw_data"

PROTEINGYM_12_SPECS: list[dict[str, object]] = [
    {
        "key": "gb1_olson",
        "display_name": "GB1 (Olson 2014)",
        "family": "IgG-binding domain",
        "pdb_id": "1PGA",
        "uniprot_id": "P06654",
        "chain_id": "A",
        "csv_file": "SPG1_STRSG_Olson_2014.csv",
        "has_epistasis": True,
        "functional_sites": [25, 27, 28, 31, 35, 39, 40, 43],
    },
    {
        "key": "gfp_sarkisyan",
        "display_name": "avGFP (Sarkisyan 2016)",
        "family": "Fluorescent protein",
        "pdb_id": "1EMA",
        "uniprot_id": "P42212",
        "chain_id": "A",
        "csv_file": "GFP_AEQVI_Sarkisyan_2016.csv",
        "has_epistasis": True,
        "functional_sites": [65, 66, 67, 96, 148, 203, 222],
    },
    {
        "key": "pabp_melamed",
        "display_name": "PABP RRM2 (Melamed 2013)",
        "family": "RNA-binding domain",
        "pdb_id": "1CVJ",
        "uniprot_id": "P04147",
        "chain_id": "A",
        "csv_file": "PABP_YEAST_Melamed_2013.csv",
        "has_epistasis": True,
        "functional_sites": [],
    },
    {
        "key": "yap1_araya",
        "display_name": "YAP1 WW (Araya 2012)",
        "family": "WW signaling domain",
        "pdb_id": None,
        "uniprot_id": "P46937",
        "chain_id": "A",
        "csv_file": "YAP1_HUMAN_Araya_2012.csv",
        "has_epistasis": True,
        "functional_sites": [],
    },
    {
        "key": "tem1_stiffler",
        "display_name": "TEM-1 (Stiffler 2015)",
        "family": "Beta-lactamase",
        "pdb_id": "1BTL",
        "uniprot_id": "P62593",
        "chain_id": "A",
        "csv_file": "BLAT_ECOLX_Stiffler_2015.csv",
        "has_epistasis": False,
        "functional_sites": [45, 48, 105, 141],  # S70, K73, S130, E166 in PDB 1BTL offset
    },
    {
        "key": "ubq_mavor",
        "display_name": "Ubiquitin (Mavor 2016)",
        "family": "Ubiquitin fold",
        "pdb_id": "1UBQ",
        "uniprot_id": "P0CG53",
        "chain_id": "A",
        "csv_file": "RL401_YEAST_Mavor_2016.csv",
        "has_epistasis": False,
        "functional_sites": [8, 44, 48, 63, 70],
    },
    {
        "key": "ccdb_tripathi",
        "display_name": "CcdB (Tripathi 2016)",
        "family": "Bacterial toxin",
        "pdb_id": "3VUB",
        "uniprot_id": "P62554",
        "chain_id": "A",
        "csv_file": "CCDB_ECOLI_Tripathi_2016.csv",
        "has_epistasis": False,
        "functional_sites": [],
    },
    {
        "key": "rash_bandaru",
        "display_name": "H-Ras (Bandaru 2017)",
        "family": "Small GTPase",
        "pdb_id": "5P21",
        "uniprot_id": "P01112",
        "chain_id": "A",
        "csv_file": "RASH_HUMAN_Bandaru_2017.csv",
        "has_epistasis": False,
        "functional_sites": [12, 13, 16, 61],
    },
    {
        "key": "sumo1_weile",
        "display_name": "SUMO1 (Weile 2017)",
        "family": "Ubiquitin-like modifier",
        "pdb_id": None,
        "uniprot_id": "P63165",
        "chain_id": "A",
        "csv_file": "SUMO1_HUMAN_Weile_2017.csv",
        "has_epistasis": False,
        "functional_sites": [],
    },
    {
        "key": "ubc9_weile",
        "display_name": "UBC9 (Weile 2017)",
        "family": "E2 conjugating enzyme",
        "pdb_id": "1U9A",
        "uniprot_id": "P63279",
        "chain_id": "A",
        "csv_file": "UBC9_HUMAN_Weile_2017.csv",
        "has_epistasis": False,
        "functional_sites": [93],
    },
    {
        "key": "nud15_suiter",
        "display_name": "NUDT15 (Suiter 2020)",
        "family": "Nudix hydrolase",
        "pdb_id": "5LPG",
        "uniprot_id": "Q9NV35",
        "chain_id": "A",
        "csv_file": "NUD15_HUMAN_Suiter_2020.csv",
        "has_epistasis": False,
        "functional_sites": [],
    },
    {
        "key": "pten_matreyek",
        "display_name": "PTEN (Matreyek 2021)",
        "family": "Tumor suppressor phosphatase",
        "pdb_id": None,
        "uniprot_id": "P60484",
        "chain_id": "A",
        "csv_file": "PTEN_HUMAN_Matreyek_2021.csv",
        "has_epistasis": False,
        "functional_sites": [124, 129, 130],
    },
]


def _download_text(urls: list[str], timeout: float = 60.0) -> str:
    last_err: Exception | None = None
    for url in urls:
        try:
            resp = requests.get(url, timeout=timeout, allow_redirects=True)
            if (
                resp.status_code == 200
                and len(resp.text) > 200
                and "git-lfs.github.com/spec/v1" not in resp.text[:200]
            ):
                return resp.text
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Download failed for {urls}: {last_err}")


def _load_best_structure(spec: dict[str, object], cache_dir: Path) -> tuple[ProteinStructure, Path]:
    """Load RCSB PDB if available and matches WT well, or fall back to AlphaFold DB."""
    key = str(spec["key"])
    pdb_id = spec.get("pdb_id")
    uniprot_id = str(spec["uniprot_id"])
    chain_id = str(spec.get("chain_id") or "A")
    DATA12_DIR.mkdir(parents=True, exist_ok=True)

    dest = DATA12_DIR / f"{key}.pdb"
    if dest.exists() and dest.stat().st_size > 500:
        return load_structure(dest, name=str(spec["display_name"])), dest

    if pdb_id:
        try:
            pdb_text = _download_text([f"https://files.rcsb.org/download/{str(pdb_id).upper()}.pdb"])
            dest.write_text(pdb_text, encoding="utf-8")
            return load_structure(dest, chain_id=chain_id, name=str(spec["display_name"])), dest
        except Exception:
            pass

    af_path = fetch_alphafold_structure(uniprot_id, cache_dir=cache_dir)
    dest.write_text(af_path.read_text(encoding="utf-8"), encoding="utf-8")
    return load_structure(dest, name=str(spec["display_name"])), dest


def _crop_structure_to_dms_window(
    pdb_path: Path,
    structure: ProteinStructure,
    df: pd.DataFrame,
    dest_path: Path,
) -> ProteinStructure:
    """For multi-domain proteins (e.g. YAP1), crop PDB to the contiguous DMS domain window."""
    mut_col = "mutant" if "mutant" in df.columns else "mutation"
    valid_muts = df[mut_col].dropna().astype(str)
    probe = valid_muts.sample(min(1500, len(valid_muts)), random_state=42)
    sample_muts: list[Mutation] = []
    for raw in probe:
        try:
            sample_muts.extend(parse_mutation_string(raw))
        except ValueError:
            continue

    seq = structure.sequence
    L = len(seq)
    best_offset, best_hits = 0, -1
    for off in range(-100, 450):
        hits = sum(1 for m in sample_muts if 0 <= m.pos - off - 1 < L and seq[m.pos - off - 1] == m.wt)
        if hits > best_hits:
            best_hits = hits
            best_offset = off

    matched_indices = [
        m.pos - best_offset - 1
        for m in sample_muts
        if 0 <= m.pos - best_offset - 1 < L and seq[m.pos - best_offset - 1] == m.wt
    ]
    if not matched_indices or L <= 320:
        return structure

    # Crop to [min_idx - 5, max_idx + 5] if DMS only covers a compact domain inside a large AlphaFold model
    lo_idx = max(0, min(matched_indices) - 5)
    hi_idx = min(L - 1, max(matched_indices) + 5)
    if (hi_idx - lo_idx + 1) >= 0.75 * L:
        return structure

    keep_resseqs = {structure.residues[i].resseq for i in range(lo_idx, hi_idx + 1)}
    cropped_lines = []
    for line in structure.pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 26:
            try:
                rs = int(line[22:26].strip())
            except ValueError:
                continue
            if rs in keep_resseqs:
                cropped_lines.append(line)
        elif line.startswith("END"):
            cropped_lines.append(line)
    dest_path.write_text("\n".join(cropped_lines) + "\n", encoding="utf-8")
    return load_structure(dest_path, name=structure.name)


def align_dms(
    df: pd.DataFrame,
    structure: ProteinStructure,
    *,
    max_multi: int = 4000,
) -> tuple[pd.DataFrame, float]:
    """Align DMS mutations to structure sequence and return (aligned_df, match_rate)."""
    mut_col = "mutant" if "mutant" in df.columns else "mutation"
    score_col = "DMS_score" if "DMS_score" in df.columns else "fitness"
    seq = structure.sequence
    L = len(seq)

    clean = df.dropna(subset=[mut_col, score_col]).copy()
    is_multi = clean[mut_col].astype(str).str.contains(":", regex=False)
    singles = clean[~is_multi]
    multis = clean[is_multi]
    if len(multis) > max_multi:
        multis = multis.sample(max_multi, random_state=42)
    work = pd.concat([singles, multis], ignore_index=True)

    probe = work[mut_col].astype(str).sample(min(1500, len(work)), random_state=42)
    sample_muts: list[Mutation] = []
    for r in probe:
        try:
            sample_muts.extend(parse_mutation_string(r))
        except ValueError:
            continue

    best_offset, best_hits = 0, -1
    for off in range(-120, 450):
        hits = sum(1 for m in sample_muts if 0 <= m.pos - off - 1 < L and seq[m.pos - off - 1] == m.wt)
        if hits > best_hits:
            best_hits = hits
            best_offset = off

    rows: list[dict[str, object]] = []
    for raw_mut, val in zip(work[mut_col].astype(str), work[score_col], strict=True):
        try:
            muts = parse_mutation_string(raw_mut.strip())
        except ValueError:
            continue
        if not muts:
            continue
        shifted: list[Mutation] = []
        ok = True
        for m in muts:
            np_pos = m.pos - best_offset
            if not (1 <= np_pos <= L) or seq[np_pos - 1] != m.wt:
                ok = False
                break
            shifted.append(Mutation(pos=np_pos, wt=m.wt, mut=m.mut))
        if ok:
            rows.append(
                {
                    "mutation": format_mutations(shifted),
                    "fitness": float(val),
                    "num_mutations": len(shifted),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.drop_duplicates(subset=["mutation"]).reset_index(drop=True)
    match_rate = len(out) / max(len(work), 1)
    return out, float(match_rate)


def prepare_proteingym12(
    *,
    extract_plm: bool = True,
    model_name: str = "esm2_150m",
    strategy: str = "masked-marginal",
) -> list[dict[str, object]]:
    """Download, align, and pre-extract ESM-2 features for all 12 ProteinGym benchmarks."""
    cache_root = configure_local_hf_cache()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    DATA12_DIR.mkdir(parents=True, exist_ok=True)
    RAW12_DIR.mkdir(parents=True, exist_ok=True)

    scorer = (
        ESM2Scorer(model_name=model_name, strategy=strategy, cache_dir=cache_root)  # type: ignore[arg-type]
        if extract_plm
        else None
    )

    manifest: list[dict[str, object]] = []
    for spec in PROTEINGYM_12_SPECS:
        key = str(spec["key"])
        csv_file = str(spec["csv_file"])
        raw_csv = RAW12_DIR / f"{key}_raw.csv"
        if not raw_csv.exists():
            print(f"[{spec['display_name']}] Downloading {csv_file}...")
            urls = [
                f"https://hf-mirror.com/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/{csv_file}",
                f"https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/{csv_file}",
            ]
            raw_csv.write_text(_download_text(urls), encoding="utf-8")

        df_raw = pd.read_csv(raw_csv)
        structure, pdb_path = _load_best_structure(spec, cache_root)
        aligned_path = RAW12_DIR / f"{key}_aligned12.csv"

        # Check alignment quality; if < 0.85, try AlphaFold DB + domain window crop
        aligned, rate = align_dms(df_raw, structure)
        if rate < 0.85:
            af_path = fetch_alphafold_structure(str(spec["uniprot_id"]), cache_dir=cache_root)
            pdb_path.write_text(af_path.read_text(encoding="utf-8"), encoding="utf-8")
            af_struct = load_structure(pdb_path, name=str(spec["display_name"]))
            af_struct = _crop_structure_to_dms_window(pdb_path, af_struct, df_raw, pdb_path)
            aligned_af, rate_af = align_dms(df_raw, af_struct)
            if rate_af > rate:
                structure, aligned, rate = af_struct, aligned_af, rate_af

        aligned.to_csv(aligned_path, index=False)
        n_s = int((aligned["num_mutations"] == 1).sum())
        n_m = int((aligned["num_mutations"] >= 2).sum())
        print(
            f"  -> {spec['display_name']}: L={structure.length} aa | "
            f"aligned={len(aligned)} (singles={n_s}, multi={n_m}, match={rate*100:.1f}%)"
        )

        if scorer is not None:
            _ = scorer.score_landscape(structure.sequence)
            _ = scorer.get_residue_embeddings(structure.sequence)

        manifest.append(
            {
                **spec,
                "pdb_path": str(pdb_path),
                "aligned_csv": str(aligned_path),
                "length": structure.length,
                "n_singles": n_s,
                "n_multi": n_m,
                "match_rate": round(rate, 4),
            }
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 12 ProteinGym DMS assays & ESM-2 features.")
    parser.add_argument("--model", type=str, default="esm2_150m")
    parser.add_argument("--strategy", type=str, default="masked-marginal")
    parser.add_argument("--no-plm", action="store_true")
    args = parser.parse_args()
    prepare_proteingym12(extract_plm=not args.no_plm, model_name=args.model, strategy=args.strategy)


if __name__ == "__main__":
    main()
