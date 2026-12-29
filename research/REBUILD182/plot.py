"""Render audited REBUILD182 rows only. Called by audit.py, never by the trainer."""
import math

from PIL import Image, ImageDraw

from research.REBUILD180.plot import SCALE, INK, GRID, SOFT, font, pale, symlog, aggregate

COLORS = {'G': '#007369', 'L': '#B04917', 'A': '#6043A7'}
WIDTH, LEFT, RIGHT = 1880, 190, 1790
LOW, HIGH = .075, .350


def curves(rows):
    """Keep the complete signed series alongside the plot for exact inspection."""
    return dict(updates=[r['step'] for r in rows],
                scored=[r['deployments'] for r in rows],
                requests=[r['arrivals'] for r in rows],
                reward_s=[r['reward'] for r in rows],
                reward_8_s=[-aggregate(rows[i-8:i]) if i >= 8 else None
                            for i in range(1, len(rows)+1)],
                severe=[r['pending_10k'] for r in rows])


def render(group):
    """Draw small multiples with common axes. The signed Reward is always nonpositive."""
    first = next(iter(group.values()))['curves']
    n = len(first['updates'])
    dev = sorted(next(iter(group.values())).get('dev', {}))
    for item in group.values():
        c = item['curves']
        if (c['updates'] != first['updates'] or c['scored'] != first['scored']
                or sorted(item.get('dev', {})) != dev):
            raise ValueError('Unequal horizons or development panels')

    sections = [
        ('01   逐批训练 Reward', '浅色为每批原值，深色为最近 8 批按请求数加权的均值。纵轴从 0 至 −0.25 秒为线性刻度，以下为对数刻度。', 288),
        ('02   正常时延区间', '线性放大至 −75 至 −350 毫秒。上、下边缘三角分别标出高于或低于窗口的每一批原值。', 260),
        ('03   严重积压比例', '每根柱表示当批未完成请求超过 10,000 的周期边界占比，分母为 12 个计分边界。', 116),
    ]
    if dev:
        sections.append(('04   共同场景评估', '同一组 3 条 12 周期开发流，温度 0.20。每点为更新后独立评估并自然结清的全请求加权 Reward，刻度同图 01。', 254))
    count = len(group)
    height = 220 + sum(144+count*(h+74) for _, _, h in sections) + 90
    if dev:
        height += 60 + count*40
    image = Image.new('RGB', (WIDTH*SCALE, height*SCALE), 'white')
    draw = ImageDraw.Draw(image)

    def xy(x, y):
        return round(x*SCALE), round(y*SCALE)

    def label(x, y, value, size=21, color=INK, bold=False, align='lm', limit=None):
        text = str(value)
        while limit and font(size, bold).getlength(text) > limit*SCALE and size > 12:
            size -= 1
        if limit and font(size, bold).getlength(text) > limit*SCALE:
            raise ValueError('Label too long: '+text)
        draw.text(xy(x, y), text, fill=color, font=font(size, bold), anchor=align)

    def line(x, y, u, v, color, width=1):
        draw.line((xy(x, y), xy(u, v)), fill=color, width=max(1, round(width*SCALE)))

    def X(k):
        return LEFT + (RIGHT-LEFT)*k/n

    tick = next(m*10**i for i in range(5) for m in (1, 2, 4, 5) if 10*m*10**i >= n)
    ticks = [k for k in range(0, n, tick) if n-k > tick*.55] + [n]
    scored = [0] + first['scored']
    label(68, 42, 'Agent-D   /   REBUILD182', 24, COLORS['G'], True)
    label(RIGHT, 42, '真实物理仿真    ·    随机初始化', 22, SOFT, align='rm')
    label(66, 98, '联合部署的学习曲线', 43, INK, True)
    label(RIGHT, 98, 'Reward = −全请求平均端到端时延（秒）    越接近 0 越好', 25, align='rm')
    label(68, 153, '每批 4 条轨迹 × 3 次部署，采样后更新一次。训练第 k 批由第 k−1 次更新后的策略采样。累计计分步不含额外承接及评估。', 22, SOFT)
    line(68, 188, RIGHT, 188, GRID)
    y = 220
    for idx, (title, note, h) in enumerate(sections):
        zoom, risk, validation = idx == 1, idx == 2, idx == 3
        label(68, y, title, 29, INK, True)
        label(RIGHT, y, note, 20, SOFT, align='rm', limit=1310)
        y += 32
        if zoom:
            levels = [LOW, .125, .175, .225, .275, HIGH]
        elif risk:
            levels = [0., .5, 1.]
        else:
            peak = max(max(p['mean_s'] for p in entry['dev'].values()) if validation
                       else -min(entry['curves']['reward_s']) for entry in group.values())
            levels = [0., .25]+[10.**i for i in range(1+math.ceil(math.log10(max(1., peak))))]
        for source, entry in group.items():
            color = COLORS[source[0]]
            c = entry['curves']
            top, bottom = y+44, y+44+h

            def Y(d):
                if zoom:
                    return top+h*(d-LOW)/(HIGH-LOW)
                if risk:
                    return bottom-h*d
                return top+h*symlog(d)/symlog(levels[-1])

            if validation:
                points = [(k, entry['dev'][k]['mean_s']) for k in dev]
                stat = f'第 {dev[-1]} 次更新后     −{points[-1][1]:,.5f} 秒'
            elif risk:
                points = [(k, v/12) for k, v in zip(c['updates'], c['severe'])]
                severe = sum(c['severe'])
                stat = f'过万边界 / 计分边界    {severe:,} / {scored[-1]:,}    ({severe/scored[-1]:.2%})'
            else:
                points = [(k, -v) for k, v in zip(c['updates'], c['reward_s'])]
                if zoom:
                    stat = (f'高于窗口  {sum(d < LOW for _, d in points)} 批     '
                            f'低于窗口  {sum(d > HIGH for _, d in points)} 批')
                else:
                    stat = (f'{n:,} 次更新    /    {scored[-1]:,} 次计分部署     '
                            f'末 8 批加权 Reward    −{-c["reward_8_s"][-1]:,.5f} 秒')
            line(LEFT, y+7, LEFT+32, y+7, color, 5)
            label(LEFT+44, y+7, f'{source}    /    种子 {entry["seed"]}', 20, color, True)
            label(RIGHT, y+7, stat, 19, SOFT, align='rm', limit=900)
            if not zoom and not risk:
                draw.rectangle((xy(LEFT, Y(LOW)), xy(RIGHT, Y(HIGH))), fill='#EFF7F6')
            for k in ticks:
                line(X(k), top, X(k), bottom, '#E9F0F4')
            for d in levels:
                v = Y(d)
                line(LEFT, v, RIGHT, v, GRID if d else '#7D96AB')
                text = (f'{d:.0%}' if risk else f'−{1000*d:.0f}' if zoom else
                        '0' if not d else f'−{d:,.2f}' if d < 1 else f'−{d:,.0f}')
                label(LEFT-18, v, text, 18, SOFT, align='rm')
            if risk:
                for k, d in points:
                    if d:
                        line(X(k), bottom, X(k), Y(d), color, min(15, .78*(RIGHT-LEFT)/n))
            else:
                series = [(points, not validation)]
                if not validation:
                    series.append(([(k, -v) for k, v in zip(c['updates'], c['reward_8_s'])
                                    if v is not None], False))
                for items, faint in series:
                    ink = pale(color) if faint else color
                    coords = [(X(k), Y(d)) for k, d in items]
                    for (x, v), (u, w) in zip(coords, coords[1:]):
                        if max(v, w) < top or min(v, w) > bottom:
                            continue
                        # Clip each segment in the zoom. Never join two non-adjacent batches.
                        a, b = (min(bottom, max(top, z)) for z in (v, w))
                        slope = (u-x)/(w-v) if w != v else 0.
                        line(x+(a-v)*slope, a, u+(b-w)*slope, b, ink, 1.4 if faint else 3.3)
                    for x, v in coords:
                        if top-.001 <= v <= bottom+.001:
                            r = 5 if validation else min(3, .38*(RIGHT-LEFT)/n)
                            draw.ellipse((xy(x-r, v-r), xy(x+r, v+r)), fill=ink)
                        elif faint:
                            edge, dy = (top-9, 8) if v < top else (bottom+9, -8)
                            half = min(4, .42*(RIGHT-LEFT)/n)
                            draw.polygon([xy(x, edge), xy(x-half, edge+dy), xy(x+half, edge+dy)], fill=color)
            y = bottom+30
        label(LEFT-32, y+9, 'Actor 更新', 18, INK, True, 'rm')
        label(LEFT-32, y+40, '累计计分步', 18, SOFT, align='rm')
        for k in ticks:
            label(X(k), y+9, k, 19, INK, True, 'mm')
            label(X(k), y+40, f'{scored[k]:,}', 18, SOFT, align='mm')
        y += 112
    if dev:
        width = (RIGHT-336)/len(dev)
        label(68, y, '开发 Reward（秒）', 20, SOFT, True)
        for j, k in enumerate(dev):
            label(336+(j+.5)*width, y, f'第 {k} 次', 19, SOFT, align='mm')
        for source, entry in group.items():
            y += 40
            color = COLORS[source[0]]
            label(68, y, source, 21, color, True)
            for j, k in enumerate(dev):
                label(336+(j+.5)*width, y, f'−{entry["dev"][k]["mean_s"]:,.5f}', 20, color,
                      align='mm', limit=width-10)
    line(68, height-66, RIGHT, height-66, GRID)
    label(68, height-33, '统计保留所有失败。每条计分轨迹内，起始积压的既有等待计入一次。深色均线从第 8 批开始。', 19, SOFT)
    label(RIGHT, height-33, '图 01 浅绿色背景对应图 02 放大窗口。', 19, SOFT, align='rm')
    return image.resize((WIDTH, height), Image.Resampling.LANCZOS)
