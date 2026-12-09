from pathlib import Path
import numpy as np
import pandas as pd

R = Path("datos/crudos")
tr = sorted((R / "train").glob("*__horizontal_well.csv"))
te = sorted((R / "test").glob("*__horizontal_well.csv"))
print("pozos train:", len(tr), "| pozos en test local (ejemplo):", len(te))

w = pd.read_csv(tr[0])
print("\nColumnas:", w.columns.tolist())
print(w.head(3).T)
tw = pd.read_csv(str(tr[0]).replace("horizontal_well", "typewell"))
print("\nTypewell:", tw.columns.tolist(), "filas:", len(tw))
print(tw.head(3))

# Donde esta la zona de evaluacion (TVT_input vacio) en train
filas = []
se = 0.0
n_eval = 0
for f in tr:
    d = pd.read_csv(f)
    nan = d["TVT_input"].isna()
    primero = int(nan.values.argmax()) if nan.any() else -1
    al_final = bool(nan.iloc[primero:].all()) if primero >= 0 else None
    if primero > 0:
        ultimo = d["TVT_input"].iloc[:primero].dropna().iloc[-1]
        e = d.loc[nan, "TVT"] - ultimo
        se += float((e ** 2).sum())
        n_eval += int(e.notna().sum())
    filas.append(dict(pozo=f.name.split("__")[0], n=len(d), n_nan=int(nan.sum()),
                      primer_nan=primero, nan_al_final=al_final,
                      tvt_nan=int(d["TVT"].isna().sum()), gr_nan=int(d["GR"].isna().sum())))
r = pd.DataFrame(filas)
r["frac_eval"] = r["n_nan"] / r["n"]
print("\nResumen por pozo:")
print(r.describe().T)
print("\nPozos donde los NaN no estan todos al final:", int((r["nan_al_final"] == False).sum()))
print("Pozos sin zona de evaluacion:", int((r["primer_nan"] == -1).sum()))
if n_eval:
    print("\nRMSE de 'repetir el ultimo TVT conocido' en train:", round((se / n_eval) ** 0.5, 3))

# Formato del envio
ss = pd.read_csv(R / "sample_submission.csv")
print("\nsample_submission:", ss.shape)
print(ss.head(3))
if te:
    t = pd.read_csv(te[0])
    p = te[0].name.split("__")[0]
    idx = t.index[t["TVT_input"].isna()]
    print("\nPozo test", p, "| filas NaN en TVT_input:", len(idx),
          "| indices", idx.min(), "a", idx.max())
    ids = ss[ss["id"].str.startswith(p + "_")]["id"]
    print("ids en sample_submission para ese pozo:", len(ids), "|", ids.iloc[0], "...", ids.iloc[-1])

r.to_csv("datos/resumen_pozos.csv", index=False)