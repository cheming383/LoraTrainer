'use strict';

const matrixAxes = {pose: '姿势与种子', step: '训练步数', run: '训练任务'};
let matrixData = null;
let matrixLoad = 0;

function matrixControls() {
    return `<div class="panel" id="trainingMatrix"><h2>已有训练验证图</h2>
        <div class="row matrix-controls">
            <label>固定变量<select id="matrixAxis">${options(Object.entries(matrixAxes),'pose')}</select></label>
            <label>固定值<select id="matrixValue"></select></label>
            <button data-action="swapMatrix">交换行列</button>
            <button data-action="refreshMatrix">刷新验证图</button>
        </div>
        <p id="matrixPrompt" class="muted" hidden></p>
        <div class="matrix-scroll" id="matrixGrid"></div></div>`;
}

async function refreshMatrix() {
    const panel = $('trainingMatrix');
    if (!panel) return;
    const request = ++matrixLoad;
    const response = await api('/api/v2/training-samples?dataset=' + encodeURIComponent(state.active));
    if (request !== matrixLoad || panel !== $('trainingMatrix')) return;
    if (JSON.stringify(response) === JSON.stringify(matrixData)) return;
    matrixData = response;
    renderMatrix(true);
}

function matrixLabel(axis, key) {
    if (axis === 'step') return `${key} 步`;
    if (axis === 'pose') {
        const pose = matrixData.poses.find(entry => entry.id === key);
        return `${pose.label} · ${pose.seed === null ? '种子未知' : 'seed ' + pose.seed}`;
    }
    const run = matrixData.runs.find(entry => entry.id === key);
    return run.label;
}

function matrixHeader(axis, key) {
    const label = e(matrixLabel(axis, key));
    if (axis === 'pose') {
        const pose = matrixData.poses.find(entry => entry.id === key);
        return `<span title="${e(pose.prompt)}">${label}</span>`;
    }
    if (axis !== 'run') return label;
    const run = matrixData.runs.find(entry => entry.id === key);
    const p = run.parameters;
    const details = [p.rank != null && `Rank ${p.rank}`, p.accum != null && `累积 ${p.accum}`,
        p.lr != null && `LR ${p.lr}`, p.resolution && p.resolution].filter(Boolean).join(' · ');
    return `<span title="${e(run.id)}">${label}</span>${details ? `<br><span class="muted">${e(details)}</span>` : ''}`;
}

function matrixCell(images) {
    if (!images) return '<td class="muted">暂无图片</td>';
    const links = images.map((image, index) => {
        const url = '/api/v2/training-sample?dataset=' + encodeURIComponent(state.active) +
            '&file=' + encodeURIComponent(image.file);
        return `<a href="${e(url)}" target="_blank" rel="noopener" ${index ? 'class="matrix-alt"' : ''} title="${e(image.file)}">${
            index ? '另一个版本' : '<img loading="lazy" src="' + e(url) + '" alt="打开验证原图">'}</a>`;
    });
    return `<td>${links.join('')}</td>`;
}

function renderMatrix(updateValues = false) {
    if (!matrixData || !$('matrixGrid')) return;
    const axis = $('matrixAxis').value;
    const choice = $('matrixValue');
    const grid = $('matrixGrid');
    const {scrollLeft, scrollTop} = grid;
    const keys = (dimension, rows) => {
        const unique = [...new Set(rows.map(image => image[dimension]))];
        return dimension === 'step' ? unique.sort((a,b) => a-b) : unique;
    };
    if (updateValues) {
        const previous = choice.value;
        const values = keys(axis, matrixData.images);
        choice.innerHTML = options(values.map(key => [String(key), matrixLabel(axis,key)]), previous);
        if (axis === 'step' && !values.some(key => String(key) === previous) && values.length) {
            choice.value = String(values.at(-1));
        }
    }
    const prompt = axis === 'pose' ? matrixData.poses.find(entry => entry.id === choice.value)?.prompt : '';
    $('matrixPrompt').textContent = prompt || '';
    $('matrixPrompt').hidden = !prompt;
    if (!matrixData.images.length) {
        grid.innerHTML = '<p class="muted">当前工作集还没有已保存的验证图。出图后可刷新。</p>';
        return;
    }
    const remaining = Object.keys(matrixAxes).filter(key => key !== axis);
    if ($('trainingMatrix').dataset.swap === 'true') remaining.reverse();
    const [rowAxis, columnAxis] = remaining;
    const filtered = matrixData.images.filter(image => String(image[axis]) === choice.value);
    const axes = axis === 'run' ? filtered : matrixData.images;
    const rowKeys = keys(rowAxis, axes);
    const columnKeys = keys(columnAxis, axes);
    const lookup = new Map();
    for (const image of filtered) {
        const id = JSON.stringify([image[rowAxis], image[columnAxis]]);
        if (!lookup.has(id)) lookup.set(id, []);
        lookup.get(id).push(image);
    }
    const headings = columnKeys.map(key => `<th scope="col">${matrixHeader(columnAxis,key)}</th>`).join('');
    const cells = rowKeys.map(key => {
        const images = columnKeys.map(col => matrixCell(lookup.get(JSON.stringify([key,col])))).join('');
        return `<tr><th scope="row">${matrixHeader(rowAxis,key)}</th>${images}</tr>`;
    }).join('');
    grid.innerHTML = `<table class="matrix-table"><thead><tr><th>${matrixAxes[rowAxis]} / ${matrixAxes[columnAxis]}</th>${headings}</tr></thead><tbody>${cells}</tbody></table>`;
    grid.scrollLeft = scrollLeft;
    grid.scrollTop = scrollTop;
}
