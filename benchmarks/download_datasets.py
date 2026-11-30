"""Download and align real ProteinGym DMS assays & RCSB PDB structures for benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

from protforge.io.sequence import Mutation, format_mutations, parse_mutation_string
from protforge.io.structure import ProteinStructure, load_structure

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = Path(__file__).resolve().parent / "raw_data"

# Real peer-reviewed Deep Mutational Scanning (DMS) benchmarks from ProteinGym + RCSB PDB
BENCHMARK_SPECS: list[dict[str, str]] = [
    {
        "key": "gb1_olson",
        "display_name": "GB1 (Olson 2014)",
        "pdb_id": "1PGA",
        "chain_id": "A",
        "dms_url": "https://hf-mirror.com/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv",
        "alt_url": "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv",
    },
    {
        "key": "ubq_mavor",
        "display_name": "Ubiquitin (Mavor 2016)",
        "pdb_id": "1UBQ",
        "chain_id": "A",
        "dms_url": "https://hf-mirror.com/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/RL401_YEAST_Mavor_2016.csv",
        "alt_url": "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/RL401_YEAST_Mavor_2016.csv",
    },
    {
        "key": "tem1_stiffler",
        "display_name": "TEM-1 (Stiffler 2015)",
        "pdb_id": "1BTL",
        "chain_id": "A",
        "dms_url": "https://hf-mirror.com/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/BLAT_ECOLX_Stiffler_2015.csv",
        "alt_url": "https://huggingface.co/datasets/ICML2022/ProteinGym/resolve/main/ProteinGym_substitutions/BLAT_ECOLX_Stiffler_2015.csv",
    },
]


def _download_text(url: str, alt_url: str | None = None, timeout: float = 60.0) -> str:
    last_err: Exception | None = None
    for candidate in [url, alt_url]:
        if not candidate:
            continue
        try:
            resp = requests.get(candidate, timeout=timeout, allow_redirects=True)
            if (
                resp.status_code == 200
                and len(resp.text) > 200
                and "git-lfs.github.com/spec/v1" not in resp.text[:200]
            ):
                return resp.text
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def download_pdb(pdb_id: str, dest: Path) -> Path:
    """Download an experimental crystal structure from RCSB PDB."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 500:
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    text = _download_text(url)
    dest.write_text(text, encoding="utf-8")
    return dest


def align_dms_to_structure(
    df: pd.DataFrame,
    structure: ProteinStructure,
    *,
    max_multi: int = 5000,
) -> pd.DataFrame:
    """Automatically detect sequence offset and map DMS mutants to 1-based structure indices."""
    mut_col = "mutant" if "mutant" in df.columns else "mutation"
    score_col = "DMS_score" if "DMS_score" in df.columns else "fitness"

    seq = structure.sequence
    L = len(seq)

    # Probe candidate integer offsets in [-60, +359] across a random sample of the full assay
    valid_muts = df[mut_col].dropna().astype(str)
    probe_series = valid_muts.sample(min(2000, len(valid_muts)), random_state=42)
    sample_muts: list[Mutation] = []
    for raw in probe_series:
        try:
            sample_muts.extend(parse_mutation_string(raw))
        except ValueError:
            continue

    best_offset = 0
    best_hits = -1
    for offset in range(-60, 360):
        hits = 0
        for m in sample_muts:
            idx = m.pos - offset - 1
            if 0 <= idx < L and seq[idx] == m.wt:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_offset = offset

    # Split into single mutants (keep all) and multi-mutants (cap at max_multi for fast alignment)
    clean_df = df.dropna(subset=[mut_col, score_col]).copy()
    is_multi = clean_df[mut_col].astype(str).str.contains(":", regex=False)
    singles_df = clean_df[~is_multi]
    multis_df = clean_df[is_multi]
    if len(multis_df) > max_multi:
        multis_df = multis_df.sample(max_multi, random_state=42)
    work_df = pd.concat([singles_df, multis_df], ignore_index=True)

    aligned_rows: list[dict[str, object]] = []
    for raw_mut, val in zip(work_df[mut_col].astype(str), work_df[score_col], strict=True):
        raw_mut = raw_mut.strip()
        try:
            muts = parse_mutation_string(raw_mut)
        except ValueError:
            continue
        if not muts:
            continue

        shifted: list[Mutation] = []
        valid = True
        for m in muts:
            new_pos = m.pos - best_offset
            if not (1 <= new_pos <= L) or seq[new_pos - 1] != m.wt:
                valid = False
                break
            shifted.append(Mutation(pos=new_pos, wt=m.wt, mut=m.mut))
        if valid:
            aligned_rows.append(
                {
                    "mutation": format_mutations(shifted),
                    "fitness": float(val),
                    "num_mutations": len(shifted),
                }
            )

    out_df = pd.DataFrame(aligned_rows)
    if not out_df.empty:
        out_df = out_df.drop_duplicates(subset=["mutation"]).reset_index(drop=True)
    return out_df


def prepare_all(max_variants_per_dataset: int = 2500) -> list[dict[str, str]]:
    """Download structures & DMS CSVs, align them cleanly, and save lightweight samples."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    prepared: list[dict[str, str]] = []
    for spec in BENCHMARK_SPECS:
        key = spec["key"]
        pdb_id = spec["pdb_id"]
        pdb_dest = DATA_DIR / f"{pdb_id.lower()}_{key.split('_')[0]}.pdb"
        print(f"[{spec['display_name']}] Downloading PDB {pdb_id}...")
        download_pdb(pdb_id, pdb_dest)
        structure = load_structure(pdb_dest, chain_id=spec["chain_id"], name=spec["display_name"])
        print(f"  -> Loaded chain {structure.chain_id}, length={structure.length} aa")

        raw_csv = RAW_DIR / f"{key}_raw.csv"
        if not raw_csv.exists():
            print(f"[{spec['display_name']}] Downloading ProteinGym DMS CSV...")
            try:
                csv_text = _download_text(spec["dms_url"], spec["alt_url"])
                raw_csv.write_text(csv_text, encoding="utf-8")
            except Exception as exc:
                print(f"  [WARN] Could not download {key}: {exc}")
                continue

        df_raw = pd.read_csv(raw_csv)
        aligned = align_dms_to_structure(df_raw, structure)
        if aligned.empty:
            print(f"  [WARN] Alignment yielded 0 variants for {key}, skipping.")
            continue

        # Save full aligned benchmark file in raw_data
        aligned_full = RAW_DIR / f"{key}_aligned.csv"
        aligned.to_csv(aligned_full, index=False)

        # If GB1 has both single and double mutants, create an explicit epistasis subset too
        singles = aligned[aligned["num_mutations"] == 1]
        doubles = aligned[aligned["num_mutations"] >= 2]
        print(
            f"  -> Aligned {len(aligned)} variants "
            f"(singles={len(singles)}, multi={len(doubles)})"
        )

        # Save compact stratified sample for GB1 demo inside benchmarks/data/
        if key == "gb1_olson":
            sample_parts = [singles.sample(min(400, len(singles)), random_state=42)]
            if len(doubles) > 0:
                sample_parts.append(doubles.sample(min(400, len(doubles)), random_state=42))
            gb1_sample = pd.concat(sample_parts, ignore_index=True)
            gb1_sample.to_csv(DATA_DIR / "gb1_dms_sample.csv", index=False)
            print(f"  -> Saved compact demo dataset ({len(gb1_sample)} variants) to benchmarks/data/gb1_dms_sample.csv")

        prepared.append(
            {
                "key": key,
                "display_name": spec["display_name"],
                "pdb_path": str(pdb_dest),
                "dms_path": str(aligned_full),
            }
        )
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and align ProteinGym DMS benchmarks.")
    parser.add_argument("--max-variants", type=int, default=2500)
    args = parser.parse_args()
    prepare_all(max_variants_per_dataset=args.max_variants)


if __name__ == "__main__":
    main()
