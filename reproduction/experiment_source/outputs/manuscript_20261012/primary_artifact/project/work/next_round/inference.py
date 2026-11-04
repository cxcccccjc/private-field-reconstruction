"""Frozen-scene model selection, all based on public validation before test."""
from round_common import *
from mechanism import adaptive_fit
from model_upgrade import covariance_calibration,map_fit
import types, fine_channel

def fitted_model(scene,counts,mu,rad,centers,ng,pvar,eps,views,errors,configuration,
                 alpha=0.,seed=101,symbols=10,override=None,steps=160):
    cfg=configuration[scene]['config']
    if override is not None:cfg=override
    if cfg is None:
        fn=adaptive_fit if symbols==10 else fine_channel.adaptive_fit
        return fn(counts,mu,rad,centers,ng,pvar,eps,views,alpha,steps=steps,maxrank=7,seed=seed)
    mean,cov=covariance_calibration(errors,cfg['kind'],cfg.get('shrink',.5),cfg.get('bias',True))
    fn=map_fit
    if symbols!=10:
        env=dict(map_fit.__globals__)
        env['law']=fine_channel.law;env['clock_estimate']=fine_channel.clock_estimate
        fn=types.FunctionType(map_fit.__code__,env,'map_fit_16',map_fit.__defaults__,map_fit.__closure__)
    bounds=(np.asarray(configuration[scene]['physical_lo']),np.asarray(configuration[scene]['physical_hi']))
    return fn(counts,mu,rad,centers,ng,eps,views,mean,cov,alpha,cfg['scale'],steps=steps,
              bounds=bounds,covariance_kind=cfg['kind'])

def previous_model(counts,mu,rad,centers,ng,pvar,eps,views,alpha=0.,seed=101,steps=160):
    return adaptive_fit(counts,mu,rad,centers,ng,pvar,eps,views,alpha,steps=steps,maxrank=7,seed=seed)
