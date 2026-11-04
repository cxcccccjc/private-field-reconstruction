"""Keep auxiliary and independent Scalar-D10 variance conventions distinct."""
from experiment import *
assert not (OUT/'policies.json').exists()
ct=assert_frozen();assert len(list((OUT/'public').glob('*.npz')))==96
start=time.perf_counter();checks=[]
for ca in ct['public_cases']:
    sc,seed,block,ep=ca;tag=rt.r.label(ca);path=OUT/f'public/{tag}.npz'
    vals=rt.packet(path);record=read(path.with_suffix('.json'));pk,_,y=rt.get_public('original',ca)
    old=rt.packet(rt.OUT/f'original/public/{tag}.npz')
    auxpk=dict(rt.clean_input(pk),pvar=np.maximum(.03,np.mean(pk['errors']**2,axis=(0,3))))
    rows={x['key']:x for x in record['candidates']}
    for cfg in rt.c.candidates(sc,'Scalar-D10'):
        key=uid('Scalar-D10',cfg)
        vals['Scalar-control::'+cfg['id']]=old['Scalar:'+cfg['id']]
        pred,diag=rt.c.scalar(auxpk,ep,cfg,'Scalar-D10');pred=rt.bounded(pred,auxpk)
        vals[key]=pred;rows[key]=dict(key=key,origin='new completed scalar auxiliary (recomputed public error variance)',**rt.metrics(pred,y))
        if seed==211 and block==0 and cfg['id']=='public_bias_4.0':
            direct,_=sv.fit(sc,pk,ep,'Scalar-D10',cfg)
            gap=float(np.max(abs(pred-direct)));assert gap<1e-12
            checks.append(dict(scene=sc,epsilon=ep,max_abs_gap=gap))
    record['candidates']=list(rows.values())
    record['reused']=sum(not x['origin'].startswith('new ') for x in rows.values())
    record['new']=len(rows)-record['reused']
    record['independent_scalar_grid_cache']=10
    np.savez_compressed(path,**vals);save(path.with_suffix('.json'),record)
save(OUT/'scalar_variance_roles.json',dict(recorded_utc=stamp(),before_target_selection=True,additional_public_scalar_fits=960,seconds=time.perf_counter()-start,checks=checks,
    reason='The final auxiliary solver recomputes pvar from errors; the retained independently calibrated Scalar-D10 control uses stored pvar. Preserve both original conventions consistently in public selection and target inference.',
    auxiliary='Scalar-D10:: keys; max(.03, mean(errors^2, axes=(0,3))).',control='Scalar-control:: keys; stored pvar. Select independently on the specified selection subset.',manuscript_or_original_controls_changed=False))
print('SCALAR VARIANCE ROLES COMPLETED; 960 auxiliary fits; independent original controls preserved.',flush=True)
