
import numpy as np
import plotly.graph_objects as go


def create_range_doppler_figure(
    range_axis,
    velocity_axis,
    range_doppler_map,
    detected_targets=None,
):
    """
    Create an interactive Range-Doppler heatmap.

    X-axis: Range in metres
    Y-axis: Radial velocity in m/s
    Colour: Signal power in dB
    """

    # Convert complex Range-Doppler data into power in dB
    power_map = np.abs(range_doppler_map) ** 2
    power_db = 10 * np.log10(power_map + 1e-12)

    # Create heatmap
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=range_axis,
            y=velocity_axis,
            z=power_db,
            colorscale="Turbo",
            colorbar={
                "title": "Power (dB)"
            },
            hovertemplate=(
                "Range: %{x:.2f} m<br>"
                "Velocity: %{y:.4f} m/s<br>"
                "Power: %{z:.2f} dB"
                "<extra></extra>"
            ),
            name="Range-Doppler Map",
        )
    )

    # Overlay detected target markers
    if detected_targets:
        target_ranges = [
            target.range_m for target in detected_targets
        ]

        target_velocities = [
            target.velocity_mps for target in detected_targets
        ]

        fig.add_trace(
            go.Scatter(
                x=target_ranges,
                y=target_velocities,
                mode="markers",
                marker={
                    "symbol": "circle-open",
                    "size": 11,
                    "color": "white",
                    "line": {
                        "width": 2,
                        "color": "white",
                    },
                },
                name="Detected Candidates",
                hovertemplate=(
                    "Range: %{x:.2f} m<br>"
                    "Velocity: %{y:.4f} m/s"
                    "<extra></extra>"
                ),
            )
        )

    # Dashboard layout
    fig.update_layout(
        title={
            "text": "RadarIQ — Range-Doppler Map",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="Range (m)",
        yaxis_title="Radial Velocity (m/s)",
        template="plotly_dark",
        height=650,
        margin={
            "l": 60,
            "r": 40,
            "t": 80,
            "b": 60,
        },
        hovermode="closest",
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.1)",
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.1)",
    )

    return fig
