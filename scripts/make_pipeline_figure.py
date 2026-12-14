"""Draws the processing-pipeline diagram used as Fig. 1 (writes figures/arch_pipeline.pdf).

Run from the repository root:  python scripts/make_pipeline_figure.py
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"serif","font.size":7})
fig,ax=plt.subplots(figsize=(7.2,3.3));ax.set_xlim(0,100);ax.set_ylim(0,46);ax.axis("off")
BL="#2a6fb0";GR="#eef2f6"
def box(x,y,w,h,title,lines,fc=GR,ec=BL):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=1",fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h-1.8,title,ha="center",va="top",fontweight="bold",fontsize=7.2)
    ax.text(x+w/2,y+h-5.2,"\n".join(lines),ha="center",va="top",fontsize=6.2,linespacing=1.35)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,lw=1,color="#333"))
# row 1
y=26;h=18;w=21
box(1,y,w,h,"1. Data input",["Listing snapshot CSV","930 rows, 18 columns","title, price, area,","bathrooms, status,","furnishing, parking"])
box(26,y,w,h,"2. Preprocessing",["Parse price and area","Derive BHK, locality","Drop missing/invalid rows","Remove duplicates","771 records, 152 localities"])
box(51,y,w,h,"3. Feature pipeline",["Numeric: median impute,","standardize","Categorical: mode impute,","one-hot encode","Target field excluded"])
box(76,y,w+2,h,"4. Data splitting",["Development 616 / Test 155","Validation 154 of 616","Five-fold random and","locality-grouped CV","Band cut-offs: 100, 200 lakh"])
arr(22.2,y+h/2,25.8,y+h/2);arr(47.2,y+h/2,50.8,y+h/2);arr(72.2,y+h/2,75.8,y+h/2)
# row 2
y2=3;h2=18
box(1,y2,30,h2,"5a. Regression models",["Random Forest, CatBoost,","XGBoost (application)","Ridge, KNN, Decision Tree,","Gradient Boosting","Global/locality-median baselines"])
box(35,y2,30,h2,"5b. Classification models",["Logistic Regression, KNN,","Decision Tree, SVM (RBF),","Gradient Boosting, Random","Forest, CatBoost, XGBoost","Classes: Budget, Mid, Premium"])
box(69,y2,30,h2,"6. Selection and output",["Validation MAE / accuracy","MAE, RMSE, R$^2$, accuracy,","precision, recall, F1","Flask API: estimate, band,","listings, local-context view"],fc="#e3eef9")
arr(87,y,87,y2+h2+0.4)  # splitting down
ax.add_patch(FancyArrowPatch((87,y-0.4),(87,y-0.4),arrowstyle="-"))
arr(66,y2+h2/2,68.8,y2+h2/2);pass
# connector from splitting to models
ax.plot([87,87],[y,y-2.5],color="#333",lw=1);ax.plot([87,16],[y-2.5,y-2.5],color="#333",lw=1)
arr(16,y-2.5,16,y2+h2+0.4);arr(50,y-2.5,50,y2+h2+0.4)
ax.plot([50,50],[y-2.5,y-2.5],color="#333")
plt.savefig("figures/arch_pipeline.pdf",bbox_inches="tight",pad_inches=0.03)
