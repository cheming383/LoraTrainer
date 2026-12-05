'use strict';

let QCSELECTED = new Map(), QCHIDDEN = new Set(), QCFILTERS = {};
let QCVISIBLE = [], QCVISIBILITY_BUSY = false;
const QC_METRICS = ['sim', 'blur', 'short', 'long'];

function qcSetReport(report) {
    QCREP = report;
    QCSRC = report.src || '';
    QCSELECTED.clear();
    QCHIDDEN = new Set(report._hidden || []);
    renderGallery();
}

function qcMetric(row, metric) {
    let value;
    if (metric === 'sim') value = row.ref_sim;
    else if (metric === 'blur') value = row.blur;
    else {
        const size = row.src_size;
        if (!Array.isArray(size) || size.length !== 2 || !size.every(n => Number.isFinite(n) && n > 0)) return null;
        value = metric === 'short' ? Math.min(...size) : Math.max(...size);
    }
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function qcMatches(row) {
    const group = document.getElementById('qc_visibility').value;
    const hidden = QCHIDDEN.has(row.file);
    if ((group === 'visible' && hidden) || (group === 'hidden' && !hidden)) return false;
    return QC_METRICS.every(metric => {
        const [min,max] = QCFILTERS[metric] || [null,null];
        if (min === null && max === null) return true;
        const value = qcMetric(row, metric);
        return value !== null && (min === null || value >= min) && (max === null || value <= max);
    });
}

function qcApplyFilters() {
    const filters = {};
    for (const metric of QC_METRICS) {
        const values = ['min','max'].map(bound => document.getElementById('qc_'+metric+'_'+bound).value.trim());
        const range = values.map(value => value === '' ? null : Number(value));
        if (range.some(value => value !== null && (!Number.isFinite(value) || value < (metric === 'sim' ? -1 : 0) || (metric === 'sim' && value > 1))) ||
            (range[0] !== null && range[1] !== null && range[0] > range[1])) {
            alert('请检查筛选范围，下限不能大于上限。相似度范围为 -1 至 1，其他指标为非负数。');
            return;
        }
        filters[metric] = range;
    }
    QCFILTERS = filters;
    renderGallery();
}

function qcClearFilters() {
    QCFILTERS = {};
    for (const metric of QC_METRICS) for (const bound of ['min','max']) {
        document.getElementById('qc_'+metric+'_'+bound).value = '';
    }
    renderGallery();
}

function qcSelected(row) {
    if (!QCSELECTED.has(row.file)) {
        QCSELECTED.set(row.file, !QCHIDDEN.has(row.file) && ['keep','review'].includes(row.verdict));
    }
    return QCSELECTED.get(row.file);
}

function qcToggle(checkbox) {
    const row = QCREP?.items[Number(checkbox.dataset.i)];
    if (row) QCSELECTED.set(row.file, checkbox.checked);
    galCount();
}

function qcCard(row, index) {
    const selected = qcSelected(row);
    if (!qcMatches(row)) return '';
    const hidden = QCHIDDEN.has(row.file);
    return '<div class="gcard" id="qc-card-'+index+'"><label><input type="checkbox" data-i="'+index+'" '+
        (selected?'checked':'')+' onchange="qcToggle(this)">选择 '+esc(row.file)+'</label>'+'<img loading="lazy" style="cursor:zoom-in" title="点击看大图" src="/api/img?thumb=1&f='+
        encodeURIComponent(row.local_path||QCSRC+'/'+row.file)+'" onclick="qcView('+index+')">'+
        '<div>'+vBadge(row)+(hidden?' <span class="badge b-review">已隐藏</span>':'')+'</div><div class="gmeta">'+
        vMeta(row)+(Array.isArray(row.src_size)?'<br>'+esc(row.src_size.join(' × '))+' px':'')+'</div></div>';
}

function qcSummary() {
    if (!QCREP) {
        QCVISIBLE = [];
        document.getElementById('qc_summary').textContent = '';
        galCount();
        return;
    }
    const rows = QCREP.items || [];
    const counts = {keep:0,review:0,drop:0};
    rows.forEach(row=>{const key=row.verdict||(row.status==='ok'?'review':'drop');if(key in counts)counts[key]++;});
    QCREP.summary = {...counts,total:rows.length};
    QCVISIBLE = rows.map((row,index)=>qcMatches(row)?index:-1).filter(index=>index>=0);
    const hidden = rows.filter(row=>QCHIDDEN.has(row.file)).length;
    document.getElementById('qc_summary').textContent = `共 ${rows.length} 张 ｜ 待选 ${rows.length-hidden} / 隐藏 ${hidden} ｜ 当前筛选 ${QCVISIBLE.length} 张`;
    galCount();
}

function renderGallery() {
    const gallery = document.getElementById('gallery');
    gallery.innerHTML = QCREP ? QCREP.items.map(qcCard).join('') : '';
    qcSummary();
}

function galChecked() {
    if (!QCREP) return [];
    return QCVISIBLE.filter(index=>qcSelected(QCREP.items[index]));
}

function galCount() {
    document.getElementById('gal_count').textContent = '当前显示已选 '+galChecked().length+' 张（点图看大图）';
}

function galCheck(mode) {
    if (!QCREP) return;
    for (const index of QCVISIBLE) {
        const row = QCREP.items[index];
        QCSELECTED.set(row.file, typeof mode === 'boolean' ? mode : mode === 'keep' ? row.verdict === 'keep' : ['keep','review'].includes(row.verdict));
    }
    document.querySelectorAll('#gallery input[data-i]').forEach(input=>input.checked=qcSelected(QCREP.items[Number(input.dataset.i)]));
    galCount();
}

async function qcSetVisibility(scope, hide) {
    if (QCVISIBILITY_BUSY || !QCREP?._report) return;
    const report = QCREP;
    const indexes = QCVISIBLE.filter(index=>{
        const row = report.items[index];
        return QCHIDDEN.has(row.file)!==hide && (scope==='filtered' || qcSelected(row)===(scope==='selected'));
    });
    if (!indexes.length) {
        document.getElementById('qc_filter_status').textContent = hide?'当前范围没有需要隐藏的图片。':'当前范围没有需要恢复的图片。';
        return;
    }
    const epoch = VIEW_EPOCH;
    QCVISIBILITY_BUSY = true;
    try {
        const result = await api('/api/qc/visibility','POST',{report:report._report,files:indexes.map(i=>report.items[i].file),hide});
        if (epoch!==VIEW_EPOCH || QCREP!==report) return;
        if (result.error) throw Error(result.error);
        QCHIDDEN = new Set(result.hidden);
        report._hidden = result.hidden;
        renderGallery();
        document.getElementById('qc_filter_status').textContent = `已${hide?'隐藏':'恢复'} ${indexes.length} 张。`;
    } catch(error) {
        if (epoch===VIEW_EPOCH) document.getElementById('qc_filter_status').textContent=error.message;
    } finally {
        QCVISIBILITY_BUSY=false;
    }
}
