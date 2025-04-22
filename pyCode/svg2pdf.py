import cairosvg

# 将 SVG 文件转换成 PDF
cairosvg.svg2pdf(
    url=      r'figures/figure6.svg',
    write_to= r'figures/figure6.pdf'
)
