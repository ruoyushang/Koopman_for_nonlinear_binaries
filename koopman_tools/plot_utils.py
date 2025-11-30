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