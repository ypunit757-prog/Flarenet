import os
import subprocess
import sys

PRE = "import numpy as np\nX=np.random.rand(3000,30); y=(X[:,0]+0.3*np.random.rand(3000)>0.8).astype(int)\n"
TORCH = "import torch\n_=torch.rand(600,600)@torch.rand(600,600)\n"
RF = "from sklearn.ensemble import RandomForestClassifier\nRandomForestClassifier(n_estimators=50,n_jobs=-1).fit(X,y)\n"


def xgb(n_jobs="-1"):
    return f"import xgboost\nxgboost.XGBClassifier(n_estimators=30,tree_method='hist',n_jobs={n_jobs}).fit(X,y)\nprint('fit done',flush=True)\n"


LOADED = (
    "import subprocess,os\nout=subprocess.run(['lsof','-p',str(os.getpid())],capture_output=True,text=True).stdout\n"
    "print('  loaded OpenMP libraries:',sorted({l.split()[-1] for l in out.splitlines() if 'omp' in l.lower()}) or 'none found',flush=True)\n"
)

CASES = [
    ("xgboost alone", PRE + xgb(), {}),
    ("sklearn forest, then xgboost", PRE + RF + xgb(), {}),
    ("torch, then xgboost", PRE + TORCH + xgb(), {}),
    ("torch + forest + xgboost (as in the run)", PRE + TORCH + RF + LOADED + xgb(), {}),
    ("  same, OMP_NUM_THREADS=1", PRE + TORCH + RF + xgb(), {"OMP_NUM_THREADS": "1"}),
    ("  same, xgboost n_jobs=1", PRE + TORCH + RF + xgb("1"), {}),
    (
        "  same, KMP_DUPLICATE_LIB_OK=TRUE",
        PRE + TORCH + RF + xgb(),
        {"KMP_DUPLICATE_LIB_OK": "TRUE"},
    ),
    ("xgboost imported first, then the rest", "import xgboost\n" + PRE + TORCH + RF + xgb(), {}),
]

print("python", sys.version.split()[0], "|", sys.platform)
for m in ("numpy", "scikit-learn", "xgboost", "torch"):
    try:
        from importlib.metadata import version

        print(f"  {m} {version(m)}")
    except Exception:
        print(f"  {m}: not installed")
print(
    "  env:",
    {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("OMP_", "KMP_", "DYLD_")) or k in ("CONDA_PREFIX", "VIRTUAL_ENV")
    },
)
print(
    "  brew libomp:", "yes" if os.path.exists("/opt/homebrew/opt/libomp/lib/libomp.dylib") else "no"
)
print()
for name, code, env in CASES:
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, **env},
    )
    err = (r.stderr or "").strip().splitlines()
    omp = [ln for ln in err if ln.startswith("OMP")]
    if r.returncode == 0:
        verdict = "OK"
    elif any("ModuleNotFoundError" in ln for ln in err):
        verdict = "n/a (" + err[-1] + ")"
    else:
        verdict = f"CRASH (exit {r.returncode})  " + (
            " | ".join(omp[:2]) if omp else (err[-1] if err else "")
        )
    print(f"{name:44s} {verdict}")
    for ln in r.stdout.splitlines():
        if ln.startswith("  loaded"):
            print(ln)
