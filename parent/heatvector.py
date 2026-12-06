"""Write two fully vector, landscape panels of monthly paired forecast errors."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap,to_hex
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

def heatmaps(data, folder):
    data=data.copy()
    data["gap"]=100*((data.hv60_entry_close-data.realized).abs()-(data.mid_iv-data.realized).abs())
    wide=data.pivot(index="symbol",columns="date",values="gap").sort_index()
    assert wide.shape==(30,60) and wide.count().sum()==1765
    palette=LinearSegmentedColormap.from_list("pair",["#983922","#D98863","#F9F3E8","#78B6AF","#00645F"],N=301)
    def fill(value):
        return HexColor(to_hex(palette(np.clip((value+10)/20,0.,1.))))
    ink=HexColor("#142F3D");muted=HexColor("#435866");gray=HexColor("#CDD3DA")
    for number,frame in enumerate([wide.iloc[:15],wide.iloc[15:]],1):
        pdf=Canvas(str(Path(folder)/f"heat_{number}.pdf"),pagesize=(708,332))
        def text(x,y,s,size=11,align="left",bold=False,c=ink):
            pdf.setFillColor(c);pdf.setFont("Helvetica-Bold" if bold else "Helvetica",size)
            getattr(pdf,{"left":"drawString","middle":"drawCentredString","right":"drawRightString"}[align])(x,y,str(s))
        x0,dx,annual_gap,top,dy=50,9.75,4.6,296,16.2
        xpos=lambda i: x0+i*dx+(i//12)*annual_gap
        text(0,311,"Stock",10,bold=True)
        text(704,311,"Months",10,"right",True)
        for year in range(5):
            text(xpos(year*12)+6*dx,320,2021+year,12,"middle",True)
            for m,initial in enumerate('JFMAMJJASOND'):
                text(xpos(year*12+m)+dx/2,302,initial,8.5,"middle",c=muted)
        for row,(stock,series) in enumerate(frame.iterrows()):
            yy=top-(row+1)*dy
            text(0,yy+4.0,stock.partition('.')[0],10.3,bold=True)
            text(704,yy+4.0,str(series.count())+'/60',10,'right',c=muted)
            for i,v in enumerate(series):
                xx=xpos(i)
                pdf.setFillColor(gray if pd.isna(v) else fill(v))
                pdf.rect(xx,yy+.5,dx-.25,dy-1,fill=1,stroke=0)
                if pd.isna(v):
                    pdf.setStrokeColor(HexColor("#798490"));pdf.setLineWidth(.55)
                    pdf.line(xx+1,yy+3,xx+dx-1,yy+dy-3)
        text(0,30,"60-day closer",10,bold=True)
        for j,v in enumerate([-10,-7.5,-5,-2.5,0,2.5,5,7.5,10]):
            xx=90+j*23
            pdf.setFillColor(fill(v));pdf.rect(xx,29,23,9,fill=1,stroke=0)
            if j in (0,4,8):text(xx+11.5,14,['−10','0','+10'][j//4],9,'middle',c=muted)
        text(308,30,"Option midpoint closer",10,bold=True)
        pdf.setFillColor(gray);pdf.rect(500,29,13,10,fill=1,stroke=0)
        pdf.setStrokeColor(HexColor("#798490"));pdf.line(502,30,511,37)
        text(521,30,"Missing observation",10,c=muted)
        pdf.save()

if __name__=="__main__":
    folder=Path("figures");folder.mkdir(exist_ok=True)
    heatmaps(pd.read_csv("daily_benchmark_results.csv"),folder)
