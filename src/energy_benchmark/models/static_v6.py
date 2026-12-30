"""V6 static features from saved batch-one metadata, never numeric CNN execution.

Logical visits/storage and their batch scaling are explicit proxies, not measured
memory traffic, allocation peaks, hardware rates or process energy.
"""
import math
from energy_benchmark.models.static_v4 import summarize_graph,CONV_CATEGORIES,OTHER_TENSOR_CATEGORIES

RULE='v6-saved-graph-static-features-v1'
BATCHES=(1,2,4,8,16,32,64)
ELIGIBLE=CONV_CATEGORIES|OTHER_TENSOR_CATEGORIES|{'linear'}
FEATURE_SETS={
 'compute_batch':('ln1p_conv_macs','ln1p_linear_macs','ln_weight_bytes','ln_conv_linear_io','ln_batch','inverse_batch'),
 'operator_mix':('ln_total_macs','ln_weight_bytes','ln_logical_visits','ln1p_eligible_calls','depthwise_mac_fraction','linear_mac_fraction','ln_batch','inverse_batch'),
 'memory_batch_interactions':('ln_total_macs','ln_amortized_proxy_bytes','ln_batch','inverse_batch','depthwise_mac_fraction','linear_mac_fraction','ln_batch_x_ln_macs','ln_batch_x_ln_proxy_bytes'),
}

def positive_integer(value,label):
    if type(value) is not int or value<=0:raise ValueError(label+': positive integer required')
    return value


def architecture_features(graph,parameter_count,fp32_parameter_storage_bytes):
    parameters=positive_integer(parameter_count,'parameter_count')
    weights=positive_integer(fp32_parameter_storage_bytes,'fp32_parameter_storage_bytes')
    if weights!=parameters*4:raise ValueError('FP32 parameter storage differs from4*parameters')
    summary=summarize_graph(graph) # Reuse existing independent shape/MAC/category/lineage checks.
    cats=summary['categories']
    mac=lambda category:cats.get(category,{}).get('conv_linear_macs',0)
    count=lambda category:cats.get(category,{}).get('calls',0)
    total=summary['conv_linear_macs_per_image'];conv=summary['conv_macs'];linear=summary['linear_macs']
    pointwise=mac('conv_pointwise');spatial=mac('conv_spatial');depthwise=mac('conv_depthwise');grouped=mac('conv_grouped')
    if pointwise+spatial+depthwise+grouped!=conv:raise ValueError('Convolution MAC partition mismatch')
    visits=summary['activation_io_elements_per_image']+summary['other_tensor_visits']
    depths={};details=[];maximum_output=0
    for n in summary['node_details']:
        parents=[d['node'] for d in n['input_dependencies'] if d['tensor_elements']>0 and not d['derived_parameter_or_constant']]
        eligible=n['category'] in ELIGIBLE
        if n['output_parameter_or_constant']:
            depth=0
        else:
            depth=max((depths.get(p,0) for p in parents),default=0)+int(eligible)
        depths[n['node']]=depth
        if eligible and not n['output_parameter_or_constant']:maximum_output=max(maximum_output,n['output_elements'])
        details.append(dict(node=n['node'],category=n['category'],eligible_call_depth=depth))
    calls=sum(count(c) for c in ELIGIBLE)
    features=dict(total_macs_per_image=total,conv_macs_per_image=conv,linear_macs_per_image=linear,
        standard_conv_macs_per_image=pointwise+spatial,pointwise_conv_macs_per_image=pointwise,
        depthwise_conv_macs_per_image=depthwise,other_grouped_conv_macs_per_image=grouped,
        conv_linear_equivalent_flops_per_image=2*total,
        parameter_count=parameters,fp32_weight_storage_bytes=weights,
        conv_linear_io_elements_per_image=summary['activation_io_elements_per_image'],
        other_tensor_visits_per_image=summary['other_tensor_visits'],logical_activation_visits_per_image=visits,
        max_eligible_node_output_elements=maximum_output,
        conv_calls=sum(count(c) for c in CONV_CATEGORIES),linear_calls=count('linear'),
        depthwise_calls=count('conv_depthwise'),other_grouped_calls=count('conv_grouped'),
        normalization_calls=count('normalization'),activation_calls=count('activation'),pooling_calls=count('pooling'),
        addition_calls=count('addition'),eligible_tensor_calls=calls,eligible_data_path_depth=max(depths.values()),
        depthwise_mac_fraction=depthwise/total,other_grouped_mac_fraction=grouped/total,
        pointwise_mac_fraction=pointwise/total,linear_mac_fraction=linear/total)
    return dict(schema_version='1.0',rule_version=RULE,features=features,node_audit=details,
        unavailable=dict(peak_activation_memory_bytes='Storage aliasing, tensor lifetimes, workspaces and allocator behavior are not established by these records',
            actual_dram_traffic_bytes='No measured memory traffic',full_network_flops='Only Conv2d/Linear multiply-add-equivalent operations are counted',
            residual_block_count='Addition calls are not a verified residual-block taxonomy',hardware_compute_capacity='Not derived from graph metadata',
            hardware_memory_bandwidth='Not derived from graph metadata'),
        assumptions=['Batch-one saved eval graph; FP32 logical tensor shapes',
          'Mutually exclusive convolution categories: depthwise,other-grouped,ungrouped-pointwise,ungrouped-spatial',
          'Eligible-call path depth counts the saved dataflow, not architectural block depth or fused runtime kernels'])


def batch_features(architecture,batch):
    if type(batch) is not int or batch not in BATCHES:raise ValueError('Batch must be exactly1/2/4/8/16/32/64')
    if architecture.get('rule_version')!=RULE:raise ValueError('V6 architecture rule version mismatch')
    f=architecture['features'];total=positive_integer(f['total_macs_per_image'],'MACs')
    weight=positive_integer(f['fp32_weight_storage_bytes'],'weight bytes')
    visits=positive_integer(f['logical_activation_visits_per_image'],'logical visits')
    activation_bytes=4*visits*batch
    single_weight_read_bytes=weight+activation_bytes
    amortized_bytes=single_weight_read_bytes/batch
    logbatch=math.log(batch);logmacs=math.log(total);logbytes=math.log(amortized_bytes)
    result={**f,'batch_size':batch,'ln_batch':logbatch,'inverse_batch':1/batch,
        'macs_per_batch':total*batch,'conv_linear_equivalent_flops_per_batch':2*total*batch,
        'logical_activation_visit_bytes_per_batch':activation_bytes,
        'single_weight_read_plus_visits_bytes_per_batch':single_weight_read_bytes,
        'amortized_weight_plus_visits_bytes_per_image':amortized_bytes,
        'logical_intensity_proxy_flops_per_byte':2*total*batch/single_weight_read_bytes,
        'max_eligible_node_output_bytes_batch_proxy':4*f['max_eligible_node_output_elements']*batch,
        'weight_to_logical_activation_bytes_ratio':weight/activation_bytes,
        'ln1p_conv_macs':math.log1p(f['conv_macs_per_image']),
        'ln1p_linear_macs':math.log1p(f['linear_macs_per_image']),
        'ln_weight_bytes':math.log(weight),'ln_conv_linear_io':math.log(f['conv_linear_io_elements_per_image']),
        'ln_total_macs':logmacs,'ln_logical_visits':math.log(visits),
        'ln1p_eligible_calls':math.log1p(f['eligible_tensor_calls']),
        'ln_amortized_proxy_bytes':logbytes,'ln_batch_x_ln_macs':logbatch*logmacs,
        'ln_batch_x_ln_proxy_bytes':logbatch*logbytes}
    if not all(type(v) in (int,float) and math.isfinite(v) for v in result.values()):raise ValueError('Nonfinite feature')
    return result


def representation(features,name):
    if name not in FEATURE_SETS:raise ValueError('Unknown feature representation')
    result={k:features[k] for k in FEATURE_SETS[name]}
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in result.values()):raise ValueError('Invalid predictor')
    return result
