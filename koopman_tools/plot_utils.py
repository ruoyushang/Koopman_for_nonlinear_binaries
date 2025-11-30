## Plotting functions for BOKEH

from bokeh.plotting import figure, show
from bokeh.layouts import column, row, gridplot
from bokeh.io import output_notebook
from bokeh.models import (
    Title, 
    Span,
    ColumnDataSource,
    LinearColorMapper,
    ColorBar, 
    LinearAxis,
    Range1d,
    Band,
    Whisker,
    HoverTool
)

def set_axis_styles(fig, font_size='14pt'):

    fig.xaxis.axis_label_text_font_size = font_size
    fig.xaxis.major_label_text_font_size = font_size
    fig.yaxis.axis_label_text_font_size = font_size
    fig.yaxis.major_label_text_font_size = font_size

    fig.xaxis.major_label_text_font = 'Georgia'
    fig.xaxis.axis_label_text_font = 'Georgia'
    fig.yaxis.major_label_text_font = 'Georgia'
    fig.yaxis.axis_label_text_font = 'Georgia'

    fig.xaxis.axis_label_text_font_style = 'normal'
    fig.yaxis.axis_label_text_font_style = 'normal'

    if fig.title:
        fig.title.align = 'center'
        fig.title.text_font = 'Georgia'
        fig.title.text_font_size = font_size
        fig.title.text_font_style = 'bold'

def plot_time_series_with_error(p, df, plot_error=True, color='black'):

    # Prepare data arrays
    time = df['Time']
    flux = df['Flux']
    flux_error = df['Flux_Error']

    source = ColumnDataSource(data=dict(
        x=time,
        y=flux,
        yerr=flux_error,
        err_bottom = flux - flux_error,
        err_top = flux + flux_error
    ))

    p.scatter('x', 'y', source=source, color=color, alpha = 0.7, size = 1)
    if plot_error:
        error = Whisker(base="x", upper="err_top", lower="err_bottom", source=source, level="annotation", line_width=0.5, line_alpha=0.3)
        error.upper_head.size=5
        error.lower_head.size=5
        p.add_layout(error)