"""Aggregate verified starts and report route/copy costs without subtracting drains."""
import json
import itertools
from pathlib import Path
import statistics as stats
import sys


def periodic_intervals(rows):
    """Compare observed arrivals near update boundaries; never interpolate gaps."""
    result={}
    for phase in sorted({r['phase'] for r in rows}):
        by_request=[]
        for row in rows:
            if row['phase']!=phase:
                continue
            times={e['completion_tokens']:e['seconds'] for e in row['token_events']}
            boundary,other=[],[]
            for count in range(2,1001):
                if count in times and count-1 in times:
                    (boundary if count%32==1 else other).append(
                        1000*(times[count]-times[count-1]))
            by_request.append(dict(boundary_mean_ms=stats.mean(boundary),
                                   other_mean_ms=stats.mean(other)))
        result[phase]={key:stats.median(r[key] for r in by_request)
                       for key in ('boundary_mean_ms','other_mean_ms')}
    return result


def analyze(run):
    root=run/'remote'
    rows=[json.loads(line) for line in (root/'requests.jsonl').read_text().splitlines()]
    diagnostics=[json.loads(line) for line in (root/'diagnostic-requests.jsonl').read_text().splitlines()]
    results=[]
    modes={'a':'off','o':'observe','f':'fixed','u':'online'}
    for case in sorted({r['case'] for r in rows}):
        result=dict(case=case,arms={})
        for arm,mode in modes.items():
            selected=[r for r in rows if r['kind']=='formal' and r['case']==case and r['phase'].startswith(arm)]
            phases=sorted({r['phase'] for r in selected})
            if len(selected)!=6 or len(phases)!=2:
                raise ValueError('Expected six formal samples across two independent starts')
            metrics={}
            for metric in ('ttft_seconds','server_prefill_seconds','tpot_ms','decode_tokens_per_second','total_seconds',
                           'evaluation_257_1000_tpot_ms'):
                starts=[stats.median([r[metric] for r in selected if r['phase']==p and r[metric] is not None])
                        for p in phases if any(r['phase']==p and r[metric] is not None for r in selected)]
                values=[r[metric] for r in selected if r[metric] is not None]
                metrics[metric]=dict(median_of_start_medians=stats.median(starts) if starts else None,
                                    start_medians=starts,minimum=min(values) if values else None,
                                    maximum=max(values) if values else None)
            dr=next(r for r in diagnostics if r['case']==case and r['phase']==arm+'0')
            route=dr['ablation_audit']['audit']['route_999']
            audits=[r['ablation_audit']['audit'] for r in selected]
            cost={name:stats.median(a[name] for a in audits) for name in (
                'cache_misses','cache_hits','cache_bytes','transfer_bytes','fixed_transfer_bytes',
                'fixed_apply_ms','promotions')}
            updates=[r['ablation_audit']['updates'] for r in selected]
            cost['median_update_wall_seconds']=stats.median(sum(u['update_ms'] for u in us)/1000 for us in updates)
            cost['median_drain_wall_seconds_includes_queued_inference']=stats.median(
                sum(u['drain_ms'] for u in us)/1000 for us in updates)
            cost['note']='The drain interval includes queued inference, route checks and policy planning; do not add it as independently measured overhead. Update timing excludes the subsequent JSON log write.'
            result['arms'][arm]=dict(mode=mode,metrics=metrics,route_999=route,
                hit_rate=route['hits']/route['choices'],cost=cost,
                diagnostic_phase=dr['phase'],
                diagnostic_matches_all_starts=all(r['output_ids']==dr['output_ids'] for r in selected),
                per_start_metrics={p:{metric:stats.median(r[metric] for r in selected
                    if r['phase']==p and r[metric] is not None)
                    for metric in ('ttft_seconds','server_prefill_seconds','tpot_ms','total_seconds')}
                    for p in phases},
                output_integrity=dict(
                    minimum_content_characters=min(r['content_characters'] for r in selected),
                    minimum_distinct_tail64_tokens=min(len(set(r['output_ids'][-64:])) for r in selected),
                    maximum_identical_token_run=max(len(list(group)) for r in selected
                        for _,group in itertools.groupby(r['output_ids']))),
                distinct_output_histories=len({tuple(r['output_ids']) for r in selected}))
        def metric(arm,name):return result['arms'][arm]['metrics'][name]['median_of_start_medians']
        result['comparisons']={label:dict(
            tpot_change_ms=metric(new,'tpot_ms')-metric(old,'tpot_ms'),
            tpot_change_percent=100*(metric(new,'tpot_ms')/metric(old,'tpot_ms')-1),
            decode_speed_change_percent=100*(metric(new,'decode_tokens_per_second')/metric(old,'decode_tokens_per_second')-1),
            total_time_change_seconds=metric(new,'total_seconds')-metric(old,'total_seconds'))
            for label,old,new in (('observation_a_to_o','a','o'),('fixed_placement_a_to_f','a','f'),
                                  ('prepared_online_o_to_u','o','u'),('prepared_online_a_to_u','a','u'))}
        result['comparisons_by_repetition']={}
        for repetition in ('0','1'):
            start={arm:result['arms'][arm]['per_start_metrics'][arm+repetition] for arm in modes}
            result['comparisons_by_repetition'][repetition]={label:dict(
                tpot_change_percent=100*(start[new]['tpot_ms']/start[old]['tpot_ms']-1),
                tpot_change_ms=start[new]['tpot_ms']-start[old]['tpot_ms'],
                ttft_change_seconds=start[new]['ttft_seconds']-start[old]['ttft_seconds'],
                total_time_change_seconds=start[new]['total_seconds']-start[old]['total_seconds'])
                for label,old,new in (('observation_a_to_o','a','o'),('fixed_placement_a_to_f','a','f'),
                                     ('prepared_online_o_to_u','o','u'),('prepared_online_a_to_u','a','u'))}
        result['same_output_histories_a_o']=len({tuple(r['output_ids']) for r in rows
            if r['kind']=='formal' and r['case']==case and r['phase'][0] in ('a','o')})==1
        selected=[r for r in rows if r['kind']=='formal' and r['case']==case]
        baseline=next(r for r in selected if r['phase']=='a0')['output_ids']
        result['first_divergent_output_token_from_a0']={arm:next((i for i,(a,b) in enumerate(
            zip(baseline,next(r for r in selected if r['phase']==arm+'0')['output_ids']),1)
            if a!=b),None) for arm in ('o','f','u')}
        result['periodic_intervals']=periodic_intervals(selected)
        result['periodic_intervals_note']='Median of request means, observed arrival intervals only. Every 32nd boundary is a diagnostic correlation, not a pure maintenance-cost estimate.'
        results.append(result)
    functional=[json.loads(line) for line in (root/'functional-observations.jsonl').read_text().splitlines()]
    value=dict(cases=results,aggregation='Median per independent start, then median across the two starts',
        quality_accepted=False,scope='Common prepared cache; same-prompt calibrated fixed placement; free generation',
        timing=dict(requests=len(rows),output_ids=sum(len(r['output_ids']) for r in rows),
            observed_notifications=sum(len(r['token_events']) for r in rows),
            notification_jumps=sum(r['event_token_jumps'] for r in rows),
            formal_cold_preparations=sum(r['ablation_audit']['audit']['cache_misses'] for r in rows
                                         if r['kind']=='formal')),
        functional=dict(requests=len(functional),answer_matches=sum(r['answer_matches'] for r in functional),
            scope='Short ordinary-path probes; not a quality gate for long requests using replacement'))
    if (root/'resume-checkpoint.json').exists():
        checkpoint=json.loads((root/'resume-checkpoint.json').read_text())
        value['execution_note']=checkpoint['comparison_limit']
        value['reused_phases']=checkpoint['reused_phases']
    (run/'cost-and-performance-analysis.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    return value


if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
