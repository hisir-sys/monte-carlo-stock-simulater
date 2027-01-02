"""Interactive Plotly charts."""
import numpy as np
import plotly.graph_objects as go


def compare(prices):
    """Every stock restarted at 100, so growth can be compared fairly."""
    rebased = 100 * prices / prices.iloc[0]
    fig = go.Figure([go.Scatter(x=rebased.index, y=rebased[c], name=c) for c in rebased])
    return fig.update_layout(title="Growth of 100", hovermode="x unified")


def stats(prices):
    r = np.log(prices).diff().dropna()
    return (prices.iloc[-1] / prices.iloc[0] - 1).to_frame("total return %").mul(100).assign(**{
        "volatility % a year": r.std() * np.sqrt(252) * 100,
        "worst fall %": (prices / prices.cummax() - 1).min() * 100,
    }).round(1)


def fan(values, actual=None, step=6):
    """Animated futures. `actual` draws what really happened on top."""
    days = values.shape[1] - 1
    low, mid, high = np.percentile(values, [5, 50, 95], axis=0)

    def traces(t):
        x = np.arange(t + 1)
        out = [go.Scatter(x=x, y=p[:t + 1], mode="lines", line=dict(width=0.7), opacity=0.3,
                          showlegend=False, hoverinfo="skip") for p in values[:60]]
        for y, name, style in [(low, "bad (5%)", dict(color="#ff5c6c", width=3)),
                               (mid, "middle", dict(color="#888888", width=3)),
                               (high, "good (95%)", dict(color="#3ddc84", width=3))]:
            out.append(go.Scatter(x=x, y=y[:t + 1], name=name, line=style))
        if actual is not None:
            out.append(go.Scatter(x=x, y=actual[:t + 1], name="what really happened",
                                  line=dict(color="#ffc233", width=4)))
        return out

    ts = list(range(0, days, step)) + [days]
    fig = go.Figure(traces(days), frames=[go.Frame(data=traces(t), name=str(t)) for t in ts])
    play = dict(label="▶ Play", method="animate",
                args=[None, dict(frame=dict(duration=60, redraw=False), transition=dict(duration=0))])
    top = max(np.percentile(values, 99), 0 if actual is None else actual.max())
    bottom = min(np.percentile(values, 1), np.inf if actual is None else actual.min())
    return fig.update_layout(height=520, xaxis=dict(range=[0, days], title="trading days"),
                             yaxis=dict(range=[bottom, top]),
                             updatemenus=[dict(type="buttons", buttons=[play], x=0, y=1.15,
                                               bgcolor="#ffffff", font=dict(color="#111111"))])
