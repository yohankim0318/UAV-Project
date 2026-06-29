import neuralfoil as nf
import numpy as np
import pandas as pd

AIRFOILS = {
    "ClarkY": "clarky.dat",
    "SD7037": "sd7037.dat",
    "S3021":  "s3021.dat",
    "AG35":   "ag35.dat",
}

alphas = np.arange(-5, 15.5, 0.5)
results = []

for name, dat in AIRFOILS.items():
    print(f"Analyzing {name}...")
    
    aero = nf.get_aero_from_dat_file(
        filename=dat,
        alpha=alphas,
        Re=80000,
    )
    
    cl = aero["CL"]
    cd = aero["CD"]
    ld = cl / cd
    
    best_i = np.argmax(ld)
    
    results.append({
        "Airfoil":     name,
        "max_L/D":     round(float(ld[best_i]), 1),
        "alpha@maxLD": round(float(alphas[best_i]), 1),
        "CL_max":      round(float(np.max(cl)), 3),
        "CD_min":      round(float(np.min(cd)), 5),
    })

out = pd.DataFrame(results).sort_values("max_L/D", ascending=False)
out.to_csv("airfoil_comparison.csv", index=False)
print(out.to_string(index=False))