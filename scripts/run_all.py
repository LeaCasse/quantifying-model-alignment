from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from qmaudit.models import AuditResult
from qmaudit.reporting import write_csv, write_json, write_latex_table

ROOT = Path(__file__).resolve().parents[1]


def run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True)


def main() -> None:
    run("run_grover_audit.py")
    run("run_hhl_audit.py")

    results = [
        AuditResult(
            case="Grover black-box",
            quantum_model="sqrt(N) queries",
            classical_model="N queries",
            robust_status="robust in query model",
            dominant_penalty="none",
            penalties={"oracle": 0.0},
            notes="oracle cost abstracted",
        ),
        AuditResult(
            case="Grover concrete oracle",
            quantum_model="sqrt(N) oracle calls times oracle cost",
            classical_model="N evaluations",
            robust_status="oracle-sensitive",
            dominant_penalty="oracle",
            penalties={"oracle": 1.0},
            notes="advantage depends on oracle implementation cost",
        ),
        AuditResult(
            case="HHL observable",
            quantum_model="state preparation plus observable estimation",
            classical_model="classical linear-system solve",
            robust_status="conditional",
            dominant_penalty="input",
            penalties={"input": 1.0, "output": 0.2},
            notes="requires structured input and compatible output",
        ),
        AuditResult(
            case="HHL full readout",
            quantum_model="state preparation plus full readout",
            classical_model="classical full vector output",
            robust_status="output-sensitive",
            dominant_penalty="output",
            penalties={"output": 1.0},
            notes="readout changes the task cost",
        ),
    ]
    rows = [result.to_row() for result in results]
    write_csv(ROOT / "outputs/tables/case_study_audit.csv", rows)
    write_latex_table(
        ROOT / "outputs/tables/case_study_audit.tex",
        rows,
        columns=["case", "robust_status", "dominant_penalty"],
    )
    write_json(ROOT / "outputs/reports/case_study_audit.json", {"rows": rows})
    print("Audit complete. Outputs written to outputs/.")


if __name__ == "__main__":
    main()
