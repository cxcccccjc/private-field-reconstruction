from core import *


def run():
    dest=OUT/'contract.json'
    if dest.exists():print('REPAIR CONTRACT ALREADY REGISTERED');return
    cfg=dict(registered_utc=stamp(),purpose='Repair saturated extrapolation without changing reports, deep public predictors, or complementary acquisition.',
        primary=dict(strength=.25,k=4.,weight='Unchanged closed-form public ridge rule, recalibrated on guarded Base and repaired auxiliary; retain previously public-selected partner/configuration.'),
        nullspace='Only complete directions unpenalized by both the old quadratic prior and active difference penalty. Covariance-scaled strictly positive public prior on that nullspace, strength .25/N. Already anchored directions retain their original prior.',
        envelope='Public errors b=mean(errors), s=sqrt(max(mean((errors-b)^2),.03)); per node hull of mu+[-R,R] and mu+b+[-4s,4s], intersect physical bounds and include projected public center to ensure nonempty. Apply during auxiliary optimization and guard Base before convex fusion.',
        privacy='Pure post-processing of the same D10 report and authorized public context; no additional messages, samples, or epsilon.',
        root_fix='Positive penalty on level/slope prevents free affine extrapolation; public hard envelope and finite feasible starts bound output even under local solver failure.',
        registered_ablations=['our-002','Base','Base+envelope','Anchor-only','Envelope-only','Postclip-only','Frozen-weight','repaired auxiliary'],
        sensitivity='Fixed k=2 and k=8 public-envelope sensitivities; primary k=4 is not selected on targets. Fixed .25 prior strength, no target retuning.',
        regression='All 480 previously exposed external cases plus the full 1800 retained original primary inputs; matched baseline predictions reused and input hashes checked. These are regression evidence, not untouched confirmation.',
        new_sources={
            'bike':dict(uci=275,title='Bike Sharing',field='cnt in hour.csv',scene='metro',url='https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip',bounds=[0,10000],units='rentals/hour'),
            'outdoor_temperature':dict(uci=374,title='Appliances Energy Prediction',field='T6 outdoor temperature',scene='beijing',url='https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip',bounds=[-80,80],units='degrees C'),
            'indoor_co2':dict(uci=274,title='SML2010',field='CO2_Comedor_Sensor',scene='occupancy',url='https://archive.ics.uci.edu/static/public/274/sml2010.zip',bounds=[0,10000],units='ppm')},
        new_source_rule='Different public sources, selected by measurement type before archive acquisition/inspection. Chronological first50% training,next20% public,last30% targets; same eight-observation/eight-window protocol; up to20 nonoverlapping target episodes selected by timestamps/missingness only. Two predictors and two reports, eps1/4. Source parsing may be corrected from column headers, without looking at target outcomes.',
        new_source_model='Original TimePrior and scene head,500 public-training updates. Preceding authorized history initializes each rollout. Same synthetic-event/report generation; no phone-deployment claim.',
        fresh_selection='Use the inherited seven candidate configurations per scene/budget and original uncorrected public partner-selection recipe; repair that partner and recalibrate its weight. Strong controls get independent public selection under the prior registered grids.',
        new_source_primary='Six source-budget relative mean-episode NRMSE reductions our vs Base, equally weighted; pooled MSE and worst errors mandatory. Public calibration and all policies frozen before new target predictions. No universal SOTA or probability-of-success promise.',
        statistics='Average two predictor/two report metrics within episode. Paired circular moving-block bootstrap L4,20000, sensitivities1/2/8. Conditional on finite sources. Same paired inputs, all declared cells retained.',
        stress='Diagnostic extreme positive/negative/null reports, expanding physical upper bounds, public scale/radius perturbations, and forced numerical failure. Verify finite envelope membership and absence of target metadata dependence.',
        preserved={str(x.relative_to(ROOT)):sha(x) for x in (ROOT/'outputs/current_manuscript').glob('*.pdf')},
        previous_evidence_hash=sha(OLD/'verification.json'),no_results_claimed_at_registration=True)
    save(dest,cfg);print('REGISTERED CONSTRAINT REPAIR',cfg['registered_utc'])

if __name__=='__main__':run()
