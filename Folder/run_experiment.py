import os

os.system("python src/baselines.py")
os.system("python src/catboost_model.py")
os.system("python src/patchtst_model.py")
