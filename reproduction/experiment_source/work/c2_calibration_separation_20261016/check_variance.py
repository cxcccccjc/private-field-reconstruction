from experiment import *
for sc in SCENES:
    pk,_,_=rt.get_public('original',[sc,211,0,4.])
    print(sc,'public',np.max(abs(pk['pvar']-np.maximum(.03,np.mean(pk['errors']**2,axis=(0,3))))))
    pk,*_=rt.get_target('original',[sc,101,0,0])
    print(sc,'target',np.max(abs(pk['pvar']-np.maximum(.03,np.mean(pk['errors']**2,axis=(0,3))))))
