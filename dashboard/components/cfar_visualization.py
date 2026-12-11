
import numpy as np
import plotly.graph_objects as go


def create_cfar_figure(
    range_axis,
    velocity_axis,
    detections,
):
    """
    Visualize 2D CA-CFAR detection cells.

    X-axis: Range in metres
    Y-axis: Radial velocity in m/s
    Red cells: CFAR detections
    """

    detection_map = np.asarray(detections, dtype=int)

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=range_axis,
            y=velocity_axis,
            z=detection_map,
            colorscale=[
                [0.0, "#101827"],
                [0.49, "#101827"],
                [0.5, "#101827"],
                [1.0, "#FF3B3B"],
            ],
            zmin=0,
            zmax=1,
            colorbar={
                "title": "Detection",
                "tickvals": [0, 1],
                "ticktext": ["No Detection", "Detected"],
            },
            hovertemplate=(
                "Range: %{x:.2f} m<br>"
                "Velocity: %{y:.4f} m/s<br>"
                "Detection: %{z}"
                "<extra></extra>"
            ),
            name="CFAR Detections",
        )
    )

    fig.update_layout(
        title={
            "text": "RadarIQ — 2D CA-CFAR Detection Map",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="Range (m)",
        yaxis_title="Radial Velocity (m/s)",
        template="plotly_dark",
        height=600,
        hovermode="closest",
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)

    return fig
