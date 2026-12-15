"""
ClimaCity Paris — résultats en un seul script, sans Delta Lake.

Rejoue les trois questions clés du projet sur les données du dépôt
(data/velib/parquet + data/meteo) et produit les graphiques du README :

  1. l'occupation des stations heure par heure, par temps sec et sous la pluie ;
  2. l'effet de la pluie arrondissement par arrondissement ;
  3. les profils de stations retrouvés par K-Means (k = 3) ;
  4. un modèle GBT qui prévoit le taux d'occupation, évalué sur un
     découpage temporel (on apprend sur le passé, on teste sur l'avenir).

Les chiffres sont écrits dans docs/resultats.json.

Lancer depuis la racine du dépôt :
    pip install pyspark matplotlib
    python scripts/resultats.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "docs", "img")
os.makedirs(OUT, exist_ok=True)

PLUM, ROSE, BLUE, SUN, GREY = "#2A1838", "#E5407A", "#2457D6", "#FFB938", "#86768F"
SOURCE = "Données de démonstration générées au schéma Vélib' + Météo-France (voir README)"

def signer(fig):
    fig.text(.99, .01, SOURCE, ha="right", va="bottom", fontsize=8.5, color=GREY)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#D9D3DE", "axes.labelcolor": PLUM, "xtick.color": PLUM, "ytick.color": PLUM,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 12,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": PLUM, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#EFEAF2", "grid.linewidth": 1,
})

spark = (SparkSession.builder.appName("ClimaCity-resultats").master("local[*]")
         .config("spark.ui.enabled", "false")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.sql.session.timeZone", "UTC")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------------------------------------- données
velib = (spark.read.parquet(os.path.join(DATA, "velib", "parquet"))
         .withColumn("ts", F.to_timestamp("horodatage"))
         .withColumn("velos", F.col("velos_meca") + F.col("velos_elec"))
         .withColumn("taux", F.col("velos") / F.col("capacite"))
         .filter((F.col("capacite") > 0) & F.col("taux").between(0, 1)))

meteo = (spark.read.option("header", True).option("sep", ";").option("inferSchema", True)
         .csv(os.path.join(DATA, "meteo", "paris_montsouris_horaire.csv"))
         .withColumn("ts", F.to_timestamp(F.col("AAAAMMJJHH").cast("string"), "yyyyMMddHH"))
         .select("ts", (F.col("T") - 273.15).alias("temp_c"), F.col("RR1").alias("pluie_mm")))

df = (velib.join(F.broadcast(meteo), "ts", "left")
      .withColumn("pluie", (F.col("pluie_mm") > 0).cast("int"))
      .withColumn("heure", F.hour("ts"))
      .withColumn("jour_sem", F.dayofweek("ts"))
      .withColumn("mois_n", F.month("ts"))
      .withColumn("arr", (F.col("code_arr") - 75000).cast("int"))
      .cache())

n_lignes = df.count()
n_stations = df.select("station_id").distinct().count()
debut, fin = df.agg(F.date_format(F.min("ts"), "yyyy-MM-dd"), F.date_format(F.max("ts"), "yyyy-MM-dd")).first()
resultats = {
    "lignes": n_lignes, "stations": n_stations, "arrondissements": 20,
    "periode": [debut, fin],
    "heures_de_pluie_pct": round(100 * df.select(F.avg("pluie")).first()[0], 1),
}

# ------------------------------------------- 1. occupation par heure x pluie
par_heure = (df.groupBy("heure", "pluie").agg(F.avg("taux").alias("taux"))
             .orderBy("heure").toPandas())
sec = par_heure[par_heure.pluie == 0].set_index("heure")["taux"] * 100
mouille = par_heure[par_heure.pluie == 1].set_index("heure")["taux"] * 100

glob = df.groupBy("pluie").agg(F.avg("taux").alias("t")).toPandas().set_index("pluie")["t"] * 100
resultats["occupation_sec_pct"] = round(glob[0], 1)
resultats["occupation_pluie_pct"] = round(glob[1], 1)
resultats["effet_pluie_points"] = round(glob[1] - glob[0], 1)

fig, ax = plt.subplots(figsize=(10, 5.2))
ax.plot(sec.index, sec.values, color=PLUM, lw=3, label="temps sec")
ax.plot(mouille.index, mouille.values, color=BLUE, lw=3, label="sous la pluie")
ax.fill_between(sec.index, sec.values, mouille.values, color=BLUE, alpha=.08)
ax.set_xticks(range(0, 24, 3), [f"{h} h" for h in range(0, 24, 3)])
ax.set_ylabel("Vélos présents / places (%)")
ax.set_title("Sous la pluie, les vélos restent davantage à quai")
ax.legend(frameon=False, loc="upper left")
signer(fig); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(OUT, "occupation-heure-pluie.png"), dpi=160); plt.close(fig)

# ------------------------------------- 2. effet de la pluie par arrondissement
arr = (df.groupBy("arr").pivot("pluie", [0, 1]).agg(F.avg("taux"))
       .withColumn("ecart", (F.col("1") - F.col("0")) * 100).orderBy("arr").toPandas())
resultats["arrondissements_effet_positif"] = int((arr.ecart > 0).sum())

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.bar(arr.arr.astype(str), arr.ecart, color=[ROSE if v > 0 else GREY for v in arr.ecart], width=.7)
ax.axhline(0, color=PLUM, lw=1)
ax.set_xlabel("Arrondissement")
ax.set_ylabel("Écart pluie − sec (points)")
ax.set_title("L'effet de la pluie, arrondissement par arrondissement")
signer(fig); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(OUT, "effet-pluie-arrondissements.png"), dpi=160); plt.close(fig)

# ------------------------------------------------- 3. profils K-Means (k = 3)
profils = (df.groupBy("station_id").pivot("heure", list(range(24))).agg(F.avg("taux")).na.fill(0))
heures = [str(h) for h in range(24)]
vec = VectorAssembler(inputCols=heures, outputCol="features").transform(profils)
inerties = {}
for k in range(2, 7):
    inerties[k] = KMeans(k=k, seed=42).fit(vec).summary.trainingCost
km = KMeans(k=3, seed=42).fit(vec)
centres = km.clusterCenters()
tailles = km.summary.clusterSizes
resultats["kmeans_k"] = 3
resultats["kmeans_tailles"] = [int(t) for t in tailles]
resultats["kmeans_inertie_k2_k6"] = {k: round(v, 2) for k, v in inerties.items()}

def nom_profil(c):
    matin, soir = sum(c[7:10]) / 3, sum(c[17:20]) / 3
    if soir - matin > 0.08:
        return "se remplit le soir"
    if matin - soir > 0.08:
        return "se remplit le matin"
    return "plutôt stable"

fig, ax = plt.subplots(figsize=(10, 5.2))
for c, t, col in zip(centres, tailles, [ROSE, BLUE, SUN]):
    ax.plot(range(24), [v * 100 for v in c], color=col, lw=3, label=f"{nom_profil(c)} ({t} stations)")
ax.set_xticks(range(0, 24, 3), [f"{h} h" for h in range(0, 24, 3)])
ax.set_ylabel("Occupation moyenne (%)")
ax.set_title("Trois familles de stations, retrouvées par K-Means")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3)
signer(fig); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(OUT, "profils-kmeans.png"), dpi=160); plt.close(fig)
resultats["kmeans_profils"] = [nom_profil(c) for c in centres]

# ------------------------------------------------- 4. prévision avec un GBT
w = Window.partitionBy("station_id").orderBy("ts")
feat = (df
        .withColumn("h_sin", F.sin(2 * math.pi * F.col("heure") / 24))
        .withColumn("h_cos", F.cos(2 * math.pi * F.col("heure") / 24))
        .withColumn("m_sin", F.sin(2 * math.pi * F.col("mois_n") / 12))
        .withColumn("m_cos", F.cos(2 * math.pi * F.col("mois_n") / 12))
        .withColumn("weekend", F.col("jour_sem").isin(1, 7).cast("int"))
        .withColumn("lag_1h", F.lag("taux", 1).over(w))
        .withColumn("lag_24h", F.lag("taux", 24).over(w))
        .na.drop(subset=["lag_1h", "lag_24h", "temp_c", "pluie_mm"]))

coupure = "2023-10-01"
train = feat.filter(F.col("ts") < coupure).sample(0.25, seed=1)
test = feat.filter(F.col("ts") >= coupure)
entrees = ["h_sin", "h_cos", "m_sin", "m_cos", "weekend", "temp_c", "pluie_mm", "lag_1h", "lag_24h", "capacite"]
pipe = Pipeline(stages=[
    VectorAssembler(inputCols=entrees, outputCol="brut"),
    StandardScaler(inputCol="brut", outputCol="features"),
    GBTRegressor(featuresCol="features", labelCol="taux", maxIter=40, maxDepth=5, seed=7),
])
modele = pipe.fit(train)
pred = modele.transform(test).cache()
ev = lambda m: RegressionEvaluator(labelCol="taux", predictionCol="prediction", metricName=m).evaluate(pred)
naif = pred.withColumn("prediction", F.col("lag_24h"))
ev_naif = lambda m: RegressionEvaluator(labelCol="taux", predictionCol="prediction", metricName=m).evaluate(naif)
resultats["gbt"] = {
    "train": "jusqu'au 30/09/2023 (échantillon de 25 %)", "test": "octobre à décembre 2023",
    "lignes_test": pred.count(),
    "rmse_points": round(100 * ev("rmse"), 2), "mae_points": round(100 * ev("mae"), 2), "r2": round(ev("r2"), 3),
    "naif_meme_heure_veille": {"rmse_points": round(100 * ev_naif("rmse"), 2), "r2": round(ev_naif("r2"), 3)},
}
imp = modele.stages[-1].featureImportances.toArray()
resultats["gbt"]["importance"] = {n: round(float(v), 3) for n, v in sorted(zip(entrees, imp), key=lambda x: -x[1])}

# une semaine de prévision pour une station
sid = pred.select("station_id").first()[0]
semaine = (pred.filter((F.col("station_id") == sid) & (F.col("ts") >= "2023-11-06") & (F.col("ts") < "2023-11-13"))
           .orderBy("ts").select("ts", "taux", "prediction").toPandas())
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(semaine.ts, semaine.taux * 100, color=PLUM, lw=2.2, label="réel")
ax.plot(semaine.ts, semaine.prediction * 100, color=ROSE, lw=2.2, ls="--", label="prévu par le modèle")
ax.set_ylabel("Occupation (%)")
ax.set_title(f"Station {sid}, novembre 2023 : réel et prévu")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
fig.autofmt_xdate()
signer(fig); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(OUT, "prevision-gbt.png"), dpi=160); plt.close(fig)

with open(os.path.join(ROOT, "docs", "resultats.json"), "w", encoding="utf-8") as f:
    json.dump(resultats, f, ensure_ascii=False, indent=2)
print(json.dumps(resultats, ensure_ascii=False, indent=2))
spark.stop()
