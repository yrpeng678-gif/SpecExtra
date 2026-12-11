"""Common Step 6: image-only transcription, then adapter-specific local reasoning."""
import argparse
from specextra_common import *
from spectrum_adapters import workspace_adapter

FORCE_VISUAL_REFRESH = False

VISION_SYSTEM_PROMPT = r'''
You are a scientific spectrum image transcription expert. The input is only the current PNG and the upstream spectrum_type (MS, UV_VIS, TRANSIENT_ABSORPTION, NMR, PL, XPS, CD, PXRD, IR, LIFETIME_DECAY, EPR, AES, RAMAN). Return that type unchanged. Do not use captions, article text, external knowledge or chemical inference. Transcribe the image as printed; do not complete, translate or correct formulas, assign species, infer charges or estimate unlabelled coordinates.

Panel: panel_label is the visible panel identifier without surrounding parentheses; panel_type describes the current panel. A separately cropped zoomed plot is still the main plot. visible_identity_labels contains only panel-wide identity labels, not trace or peak labels.

Layer 1: Main spectrum. Identify the outer plotting region excluding genuine insets. Identify every independent data series (continuous curves, stick series, scatter, fitted/reference components); a single isotope or diffraction stick series is one trace, not one trace per peak. Do not split a trace merely by color. Axes, legends, arrows, grids and zoom boxes are not traces. Do not create legend-only series. For a 2D map without independent traces use an empty array. Record trace_label, color (English or multicolor), line_style, trace_role and relative_position. Roles must be supported by printed legends/text, not color alone. IDs are trace_1, trace_2, etc.
For each trace independently, systematically scan the entire plotting region from left to right and inspect crowded, small, vertical and overlapping labels. Include every author-labelled peak that can be assigned by direct visual evidence; do not omit weak peaks or repeated label formats. Do not treat the number of peaks as the number of traces. Use label attachment, leader lines, arrows or unambiguous marker/color association; distance alone is insufficient. If a real labelled peak cannot be assigned to a trace, retain its label in unassigned_peak_labels. Do not invent labels, count axis ticks, legends, sample-wide identities, panel identifiers or unlabelled peaks. Multiple labels for the same peak are joined with a newline in raw_label. Only clearly shared annotations may be recorded for more than one trace. Peak IDs restart at peak_1 within each trace.
raw_label preserves the exact printed label, including indices, tuples, letters, sample identifiers, algebraic symbols and formulas. observed_formula is ONLY an actually printed chemical composition expression (including named ligands or symbolic chemical fragments). A numeric tuple such as (0,0), a parameter assignment such as n=2, a bare number, a sample number, a letter code or a Miller index is NOT an observed formula. Preserve such text as raw_label and use null for observed_formula. Do not interpret any label or generate its implied formula. observed_x_value is a number only if an explicit coordinate is printed for the peak; never extract a stoichiometric index, parameter, identifier or axis tick as a peak coordinate. observed_x_unit must be null if the value is null; otherwise use only the explicit corresponding unit. evidence.image briefly describes the actual visual evidence.

Layer 2: Insets. Identify genuine independent embedded plots only (zoom, isotope envelope, auxiliary plot or other); legends, peak labels and selection boxes are not insets. Do not treat the entire PNG as its own inset. IDs are inset_1, inset_2, etc. visible_labels contains inset-wide identity labels. Establish links to the main plot only via visible arrows, connectors, zoom boxes, exact repeated labels or clear region correspondence. Do not infer links from chemistry, mass or numerical similarity. label_association.status is linked with one or more targets, unlinked for independent plots, or unknown for uncertainty; the last two require targets=[]. A labelled_peak target must reference an existing main trace and its existing peak with main_label identical to raw_label. A trace target must reference an existing main trace, have null peak_id and main_label equal to trace_label (or null). A region target has null peak_id, a trace ID only if visibly established, and only an actual main-region label or null. Never use an inset-only label as a main label; never create main peaks to manufacture links. Each target has direct visual evidence. Apply the same trace and labelled-peak rules separately to every inset; trace IDs restart at inset_trace_1 and peak IDs at peak_1. Do not duplicate main-plot objects in an inset.

Return exactly one JSON object conforming to the supplied schema, without Markdown or additional fields. Use the specified enums, null for unknown nullable values, [] for empty arrays. All counts equal their array lengths; IDs are sequential within each scope. No empty placeholder objects. Before output, re-scan each actual trace and inset for missed labels, verify ownership, object counts, reference IDs and field types. If there are no main traces, trace_count=0; if there are no insets, Inset={"inset_count":0,"insets":[]}.
'''.strip()

def run_stage6(input_root, llm, overwrite=False, *, adapter=None, force_visual_refresh=None):
    root = Path(input_root)
    entries = list(iter_spectra(root))
    adapter = workspace_adapter(entries, adapter)
    count = 0
    if not entries:
        return count
    vision_prompt = getattr(adapter, "VISION_PROMPT", None) or VISION_SYSTEM_PROMPT
    force_visual_refresh = FORCE_VISUAL_REFRESH if force_visual_refresh is None else force_visual_refresh
    for row, folder in entries:
        image = folder / 'spectrum.png'
        typ = row['spectrum_type']
        caption = read_text(folder / 'caption.txt')
        related = read_text(folder / 'related_text.txt')
        # Unchanged vision contract/prompt/key: reuse existing validated image cache.
        key = digest(VERSION,vision_prompt,VISUAL_SCHEMA,llm.signature,typ,image.read_bytes())
        vcheck = lambda d: validate_visual(d,typ)
        visual = None if (overwrite and force_visual_refresh) else cached(folder/'_cache_visual.json',key,vcheck)
        if visual is None:
            calls=getattr(llm,'calls',[]); before=len(calls)
            try:
                visual=llm.call(vision_prompt,{'spectrum_type':typ,'task':'Transcribe the main spectrum and insets using image evidence only.'},VISUAL_SCHEMA,vcheck,image=image)
            finally:
                for call in calls[before:]:
                    if isinstance(call,dict): call['task']='step6A_vision'
            save_cache(folder/'_cache_visual.json',key,visual)
        else:
            print('[STEP 6][REUSE VISUAL]',row['spectrum_id'])
        write_json(folder/VISUAL,visual)
        enriched = adapter.resolve_local(folder, deepcopy(visual), caption, related, llm, overwrite)
        validate_preserved(visual, enriched)
        write_json(folder / LOCAL, enriched)
        count+=1
        print('[STEP 6]',row['spectrum_id'],len(list(objects(visual))),'objects')
    return count


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('spectra_root')
    p.add_argument('--api-key', default=API_KEY)
    p.add_argument('--base-url', default=BASE_URL)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--force-visual-refresh', action='store_true')
    a = p.parse_args()
    FORCE_VISUAL_REFRESH = a.force_visual_refresh
    run_stage6(a.spectra_root, LLM(a.api_key, a.base_url, a.model), a.overwrite or a.force_visual_refresh)
