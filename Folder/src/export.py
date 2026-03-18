import pandas as pd

def export_to_csv(results, path):
    df_base = pd.DataFrame(results)
    df_base.to_csv(path, index=False)
