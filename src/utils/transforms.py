# src/utils/transforms.py
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, MinMaxScaler, FunctionTransformer
import numpy as np

def get_param_transformer(colnames):
    """
    Returns a ColumnTransformer for the 31 tabular parameters.
    - RobustScaler then MinMax(-1,1) everywhere
    - log1p on 'material_properties' before scalers
    """
    param_defs = {
        'layer_thickness': ['lH','lP','lE'],
        'material_properties': ['muHh','muPh','muPe','muEe','NvH','NcH','NvE','NcE','NvP','NcP',
                                'chiHh','chiHe','chiPh','chiPe','chiEh','chiEe','epsH','epsP','epsE','Gavg'],
        'contacts': ['Wlm','Whm'],
        'recombination_gen': ['Aug','Brad','Taue','Tauh','vII','vIII']
    }
    tfs = []
    for group, cols in param_defs.items():
        cols = [c for c in cols if c in colnames]
        if not cols:
            continue
        steps = [('robust', RobustScaler()),
                 ('minmax', MinMaxScaler(feature_range=(-1,1)))]
        if group == 'material_properties':
            steps.insert(0, ('log1p', FunctionTransformer(func=np.log1p)))
        tfs.append((group, Pipeline(steps), cols))
    return ColumnTransformer(tfs, remainder='passthrough')
