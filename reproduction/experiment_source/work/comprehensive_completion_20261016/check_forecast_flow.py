"""Verify that target reference values do not enter autoregressive public forecasts."""
from completion_env import *
import channel_validation as ch
import residual_prior
rows=[]
for key in ch.SOURCES:
    dd=ch.load(key);sc=dd['name'];residual_prior.install_for_scene(sc);start=read(OUT/f'channels/data/{key}.json')['starts']['target'][0]
    for se in [101,211]:
        net=rt.s.dp.TimePrior(1);net.load_state_dict(torch.load(OUT/f'channels/models/{key}_{se}/model.pt',map_location='cpu',weights_only=True));net.eval()
        _,mu=rt.s.dp.episode(dd,net,start);changed=dict(dd,y=dd['y'].copy());changed['y'][start:]=123456.
        _,altered=rt.s.dp.episode(changed,net,start);err=float(np.max(abs(mu-altered)));assert err==0.
        rows.append(dict(source=key,predictor=se,start=start,max_forecast_change=err,future_reference_values_changed=True,public_calendar_unchanged=True))
save(OUT/'audit/forecast_information_flow.json',dict(complete=True,tests=rows,server_allowlist=rt.u.ALLOWLIST,
    scope='Target and later reference values are excluded from neural forecast generation. This test does not make the historical public observations private; their legitimacy remains a model assumption.'))
print('Future-value exclusion verified for six frozen public neural models.')
