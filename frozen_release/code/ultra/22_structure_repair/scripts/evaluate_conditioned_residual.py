"""Original frozen metrics, with mandatory explicit paired/generated model routing."""
from repair_gated_trial import *
import repair_conditioned_residual_trial as specialized

def evaluate(a):
    specialized.install(a.trial);setup();spec=protocol(a.trial)
    if a.seed not in spec['training_seeds']:raise RuntimeError('Unregistered seed')
    if a.split=='audit':
        selection=json.loads((a.trial/'SELECTION.json').read_text())
        if not selection['selected']:raise RuntimeError('No candidate selected; audit closed')
    out=a.trial/f'evaluation_{a.split}_seed{a.seed}';out.mkdir(exist_ok=False)
    ae=base_model(a);models={}
    for arm in ARMS:
        ck=torch_read(a.trial/f'{arm}_seed{a.seed}'/'head.pt')
        if ck['base_ae_sha256']!=AE_HASH or ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Adapter provenance mismatch')
        models[arm]=specialized.PairedIntensityAdapter(tail_model(ae)).eval();models[arm].delta.load_state_dict(ck['delta_state'])
    base=a.asset_root/'code/ultra';gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    g=torch_read(gp)
    if g.get('test_used') is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Generated scope violation')
    lookup={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    parent=Path(spec['parent_trial']);old_complete=json.loads((parent/'evaluation_tune_seed20260920/COMPLETE.json').read_text())
    if sha(gp)!=old_complete['generated_payload_sha256']:raise RuntimeError('Generated payload changed')
    lp=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp)!=spec['hashes']['latent']:raise RuntimeError('Latent mismatch')
    p=torch_read(lp)
    pm=torch.as_tensor(p['normalization']['parent']['channel_mean'],device='cuda').view(1,2,1,1,1)
    ps=torch.as_tensor(p['normalization']['parent']['channel_std'],device='cuda').view(1,2,1,1,1);del p
    rows=[];gens=[];checks=[];started=time.time();names=['B0']+ARMS
    projection_error=0.;low_error=0.
    with torch.no_grad():
        for number,source in enumerate(spec['splits'][a.split],1):
            item=cache_item(spec,source,a.split);gate=specialized.transport.transport_gate(item);feature=item['features'][None].cuda()
            reference=item['target'][0].numpy();lesion=item['lesion'][0].numpy().astype(bool)
            independent_reference,_=otsu_contour(reference)
            inside=item['interior'][0].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
            ring=item['lesion_ring'].numpy().astype(bool);outside=item['envelope'].numpy().astype(bool)&~lesion
            paired={'B0':torch.tanh(ae.decoder[-2](feature))[0,0].cpu().numpy()}
            for arm,model in models.items():paired[arm]=model(feature,gate,purpose='paired')[0,0].cpu().numpy()
            for arm in names:rows.append(dict(source=source,arm=arm,**scalar_metrics(paired[arm],item),**evaluate_boundary(paired[arm],independent_reference)))
            pos=lookup[source]
            # Full-resolution support is exactly the upstream source of the existing condition.
            cond=torch.nn.functional.avg_pool3d(item['raw_source_support'][None,None].float(),2)[0,0]
            if not torch.equal(cond,g['conditions_64'][pos,2]):raise RuntimeError('Extra support not matched to original condition')
            arrays={arm:{} for arm in names}
            for branch in ['lesion','null']:
                for variant in [0,1]:
                    low=g[f'{branch}_generated_low'][pos,variant:variant+1];residual=g[f'{branch}_generated_residual'][pos,variant:variant+1]
                    parent_latent=upsample_blocks(low)+residual
                    projection_error=max(projection_error,float(downsample_blocks(residual).abs().max()))
                    low_error=max(low_error,float((downsample_blocks(parent_latent)-low).abs().max()))
                    if projection_error>1e-5 or low_error>1e-5:raise RuntimeError('Original latent invariant failed')
                    latent=parent_latent.cuda()*ps+pm
                    f=ae.decoder[:-2](ae.conv_decode(latent));arrays['B0'][(branch,variant)]=torch.tanh(ae.decoder[-2](f))[0,0].cpu().numpy()
                    for arm,model in models.items():arrays[arm][(branch,variant)]=model(f,gate,purpose='generated')[0,0].cpu().numpy()
            protected=gate[0,0].cpu().numpy()==0
            for arm in names:
                x=arrays[arm];contrast=[];sup=[];excess=[];response=[];response_out=[];edge=[];bg=[];far=[]
                for v in [0,1]:
                    c=x[('lesion',v)];null=x[('null',v)]
                    contrast.append(float(c[lesion].mean()-c[ring].mean()))
                    sup.append(float((build_anatomical_support(c,lesion)[0]>0).mean()-(build_anatomical_support(reference,lesion)[0]>0).mean()))
                    excess.append(float((c-reference)[outer].mean()))
                    bg.append(float(np.abs(c-reference)[outer].mean()))
                    far.append(float(np.abs(c-reference)[item['far'][0].numpy().astype(bool)].mean()))
                    edge.append(evaluate_boundary(c,independent_reference))
                    response.append(float(np.abs(c-null)[lesion].mean()));response_out.append(float(np.abs(c-null)[outside].mean()))
                gens.append(dict(source=source,arm=arm,boundary_excess=float(np.median(excess)),support_delta=float(np.median(sup)),
                    lesion_contrast=float(np.median(contrast)),interior_diversity=float(np.abs(x[('lesion',0)]-x[('lesion',1)])[inside].mean()),
                    condition_lesion_delta=float(np.median(response)),condition_outside_delta=float(np.median(response_out)),
                    outer_absolute_error=float(np.median(bg)),far_absolute_error=float(np.median(far)),
                    **{k:float(np.median([e[k] for e in edge])) for k in edge[0]}))
                if arm!='B0':
                    unchanged=np.array_equal(paired[arm][protected],paired['B0'][protected]) and all(np.array_equal(x[k][protected],arrays['B0'][k][protected]) for k in x)
                    if not unchanged:raise RuntimeError('Protected voxels changed')
                    strength=abs(gate[0,0].cpu().numpy())
                    differences=[abs(paired[arm]-paired['B0'])]+[abs(x[k]-arrays['B0'][k]) for k in x]
                    if any(not np.isfinite(d).all() or (d-.15*strength).max()>1e-6 for d in differences):raise RuntimeError('Cumulative cap or finite check failed')
                    checks.append(dict(source=source,arm=arm,protected_exact=True,gate_fraction=float((~protected).mean())))
            if number<=3:
                display={'real':reference,'B0 AE':paired['B0'],'candidate AE':paired['B3_boundary'],
                    'B0 generated':arrays['B0'][('lesion',0)],'candidate generated':arrays['B3_boundary'][('lesion',0)]}
                env=item['envelope'].numpy();panel(out/f'preview_{number}_center.png',display,env,lesion,[64]*3)
                indices=[int(lesion.sum(axis=tuple(j for j in range(3) if j!=axis)).argmax()) for axis in range(3)]
                panel(out/f'preview_{number}_lesion.png',display,env,lesion,indices)
            pd.DataFrame(rows).to_csv(out/'PAIRED_CASES.csv',index=False);pd.DataFrame(gens).to_csv(out/'GENERATED_CASES.csv',index=False)
            print(f'GATED EVAL {a.split} {number}/{len(spec["splits"][a.split])} elapsed={time.time()-started:.1f}s',flush=True)
    pd.DataFrame(checks).to_csv(out/'PROTECTION_CASES.csv',index=False)
    dump(out/'COMPLETE.json',dict(status='EVALUATED_NOT_PROMOTED',sources=len(spec['splits'][a.split]),arms=names,seed=a.seed,
        runtime_seconds=time.time()-started,generated_payload_sha256=sha(gp),protected_voxels_exact_for_all=True,
        routing={'paired':'paired','lesion':'generated','null':'generated','variants':[0,1]},
        implementation_sha256=sha(Path(__file__)),protocol_sha256=sha(a.trial/'PROTOCOL.json'), cumulative_cap_pass=True,
        median_editable_volume_fraction=float(np.median([x['gate_fraction'] for x in checks]))))
    dump(out/'LATENT_INVARIANTS.json',{'status':'PASS','q_blockmean_maxabs':projection_error,'low_preservation_maxabs':low_error,
        'scope':'Actual unchanged conditioned and null latent inputs, two variants, evaluated split; not a decoded-image low-frequency invariance claim.'})


