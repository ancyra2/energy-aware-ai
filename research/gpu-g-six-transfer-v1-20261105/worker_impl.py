"""Registered large-batch worker using production CollectorTelemetry."""
def worker(plan,job,folder):
    # Only reachable by the explicit native-terminal --run command / claimed worker.
    require(Path(sys.prefix).resolve()==(ROOT/'.venv-cuda').resolve(),'Use .venv-cuda')
    import torch
    require(str(torch.__version__)=='2.14.0+cu126' and torch.version.cuda=='12.6','CUDA build changed; no automatic install')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==NAME,'Accepted CUDA device required; no fallback')
    plan={**plan,'reference_job':plan['references'][job['id']]}
    ref=plan['reference_job'];meta=read(ROOT/ref['reference_inference'])['runtime_metadata']
    for package,key in [('torchvision','torchvision_version'),('Pillow','pillow_version'),('torch','torch_version')]:
        require(importlib.metadata.version(package)==meta[key],'Dependency differs: '+package)
    require(torch.backends.cudnn.version()==meta['cudnn_version'] and torch.get_float32_matmul_precision()=='highest','cuDNN/precision differs')
    from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter,account_gpu_energy
    from energy_benchmark.benchmark.nvidia_collector import CollectorTelemetry
    from energy_benchmark.benchmark.prospective_v6_campaign import fp32_policy
    from energy_benchmark.benchmark.real_data import RealDataConfig
    from prospective_v6_input_adapter_v2 import real_data_adapter
    run_real_data=real_data_adapter()
    from energy_benchmark.benchmark.nvidia_counter_diagnostic import boundary_state
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    counter=telemetry=observer=None;anchors=[];result=None;observer_stopped=False
    def interrupt(signum,frame):raise InterruptedError(f'Worker terminated by signal {signum}; retaining partial trace')
    old_handler=signal.signal(signal.SIGTERM,interrupt)
    try:
        counter=audited_counter_class(NvidiaCounter)(NAME)
        require(counter.uuid==plan['gpu_uuid'] and counter.driver==plan['driver'],'NVML UUID/driver mismatch')
        save(folder/'boundary-before.json',boundary_state(True,{'uuid':counter.uuid}))
        telemetry=CollectorTelemetry(counter)
        observer=telemetry.collector
        cfg=RealDataConfig(**{**ref['config'],'environment_label':VERSION})
        rt=ref['runtime'];cp=ref['checkpoint']
        with fp32_policy('cuda'):
            result=run_real_data(cfg,ROOT/cp['path'],ROOT/ref['checkpoint_audit'],ROOT/rt['manifest'],ROOT/rt['binding'],ROOT/rt['dataset_root'],telemetry,SystemInfoCollector().collect(),panel_images=ref['panel_images'],before_measured=telemetry.start_energy,after_measured=lambda a,b:anchors.extend([a,b]))
        jp,csvp=write_real_result(result,folder)  # Retain raw inference before validation.
        save(folder/'boundary-after.json',boundary_state(True,{'uuid':counter.uuid}))
        # Same post-run sidecar/tail lifecycle as the previous controls.
        if observer:
            counter.phase='post_pipeline_tail';telemetry.finish();observer_stopped=True
            require(observer.failure is None,'Observer failed: '+str(observer.failure))
        validate_result(result,plan)
        require(telemetry.count==3 and len(anchors)==2,'Boundary lifecycle mismatch')
        energy=account_gpu_energy(telemetry.start,telemetry.end,*anchors,12288) if telemetry.start and telemetry.end else {'status':'unavailable','energy_j':None,'reason':telemetry.energy_error or 'Endpoint missing'}
        value=energy.get('energy_j');available=type(value) in (int,float) and value>0
        duration=(anchors[1]-anchors[0])/1e9
        save(folder/'outcome.json',{'version':VERSION,'job':job,'status':'completed' if available else 'energy_unavailable',
             'inference_json':str(jp),'inference_csv':str(csvp),'statistics':result['statistics'],'energy':energy,
             'pipeline_anchors_ns':anchors,'counter_energy_over_pipeline_quotient_j_per_s':value/duration if available else None,
             'quotient_is_physical_power':False,'temperature_boundaries':telemetry.boundaries,'endpoint_call_envelopes_ns':telemetry.endpoint_calls,
             'gpu_identity':{'name':counter.name,'uuid':counter.uuid,'driver':counter.driver},
             'observer_arm':job['arm'],'no_profiler':True,'historical_fit_eligible':False,'physical_validation':False,
             'environment_packages':{n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','Pillow','PyYAML')}})
        require(available,'Energy unavailable; raw evidence retained')
    finally:
        try:
            if observer and not observer_stopped:observer.stop();observer_stopped=True
            if observer:
                save(folder/'observer.json',telemetry.record())
            if telemetry:
                save(folder/'boundaries.json',{'pipeline_anchors_ns':anchors,'start':asdict(telemetry.start) if telemetry.start else None,
                     'end':asdict(telemetry.end) if telemetry.end else None,'temperature_boundaries':telemetry.boundaries,
                     'endpoint_call_envelopes_ns':telemetry.endpoint_calls,'energy_error':telemetry.energy_error})
            if counter:
                counter.phase='shutdown';counter.close()
                save(folder/'api-calls.json',{'calls':sorted(counter.api_calls,key=lambda r:r['call_id']),
                     'same_NVML_session_and_device_handle':True,'endpoint_context':'main thread; legacy start callback and third sample before post-temperature',
                     'interval_context':'background nvml-query-observer thread sharing the endpoint NVML handle',
                     'serialization_lock':False,'NVML_internal_locks_unknown':True,'new_instrumentation':'host timestamps, thread identity, phase and buffered call-log append; no new NVML query'})
        finally:signal.signal(signal.SIGTERM,old_handler)
