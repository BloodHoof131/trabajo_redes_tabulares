import json
from pathlib import Path
import numpy as np
import torch.nn as nn
from motor_crediticio import cargar_recursos, evaluar_solicitud, generar_contrafactuales, PERFIL_EJEMPLO
from scorecard import FACTOR, OFFSET, EPSILON, PUNTAJE_MINIMO, PUNTAJE_MAXIMO
from preprocesamiento import VARIABLES_NUMERICAS, VARIABLES_CATEGORICAS

base=Path(__file__).resolve().parents[1]
r=cargar_recursos()
d={'numericas':VARIABLES_NUMERICAS,'categoricas':VARIABLES_CATEGORICAS,'factor':float(FACTOR),'offset':float(OFFSET),'epsilon':EPSILON,'min':PUNTAJE_MINIMO,'max':PUNTAJE_MAXIMO,'referencia':np.sort(r['referencia'].reshape(-1)).tolist(),'ejemplo':PERFIL_EJEMPLO}
for t in ('pd','lgd'):
    p=r['preprocesador_'+t].named_transformers_
    n=p['numericas'].named_steps
    c=p['categoricas'].named_steps['codificacion']
    capas=[]
    for m in r['modelo_'+t].red:
        if isinstance(m,nn.Linear): capas.append({'tipo':'linear','w':m.weight.detach().cpu().tolist(),'b':m.bias.detach().cpu().tolist()})
        elif isinstance(m,nn.ReLU): capas.append({'tipo':'relu'})
        elif isinstance(m,nn.Tanh): capas.append({'tipo':'tanh'})
        elif isinstance(m,nn.LeakyReLU): capas.append({'tipo':'leaky','slope':m.negative_slope})
        elif isinstance(m,nn.Sigmoid): capas.append({'tipo':'sigmoid'})
        elif not isinstance(m,nn.Dropout): raise ValueError(type(m))
    if t=='pd': capas.append({'tipo':'sigmoid'})
    d[t]={'media':n['escalamiento'].mean_.tolist(),'escala':n['escalamiento'].scale_.tolist(),'mediana':n['imputacion'].statistics_.tolist(),'categorias':[a.tolist() for a in c.categories_],'capas':capas}
perfiles=[PERFIL_EJEMPLO,{**PERFIL_EJEMPLO,'term':'60 months','annual_inc':30000,'loan_amnt':20000},{**PERFIL_EJEMPLO,'loan_amnt':500,'dti':0,'revol_util':0,'revol_bal':0,'emp_length':'Desconocido'},{**PERFIL_EJEMPLO,'annual_inc':100000,'home_ownership':'OWN','purpose':'car','delinq_2yrs':3}]
d['pruebas']=[{'perfil':p,'resultado':evaluar_solicitud(p),'escenarios':generar_contrafactuales(p)} for p in perfiles]
# Los resultados del motor son escalares Python.
out=base/'aplicacion_web'/'modelos.json'
out.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
print('Exportado:',out, out.stat().st_size,'bytes')
print('Perfiles de verificacion:',len(perfiles))
