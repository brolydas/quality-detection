"""Render the descriptive Markdown report to a styled PDF using ReportLab."""
from pathlib import Path
import re
import sys
from xml.sax.saxutils import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak, KeepTogether, HRFlowable
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'output/Banana_Fiber_Quality_Report.pdf'


def inline(text):
    text=text.replace('×',' x ').replace('·',' | ').replace('–','-').replace('—','-').replace('≥','>=').replace('≤','<=')
    value=escape(text)
    value=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',value)
    value=re.sub(r'`([^`]+)`',r'<font name="Courier">\1</font>',value)
    return value


def footer(canvas,doc):
    w,h=doc.pagesize
    canvas.setStrokeColor(colors.HexColor('#D4DDD4'));canvas.line(19*mm,17*mm,w-19*mm,17*mm)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#64736A'))
    canvas.drawString(19*mm,12*mm,'FIBER QUALITY LAB  |  Monu Prakash Nagar  |  24118066')
    canvas.drawRightString(w-19*mm,12*mm,str(doc.page))


def main():
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyClean',fontName='Helvetica',fontSize=10.1,leading=14.7,spaceAfter=8.2,textColor=colors.HexColor('#24382D'),splitLongWords=True))
    styles.add(ParagraphStyle(name='SectionClean',fontName='Helvetica-Bold',fontSize=15.5,leading=19,spaceBefore=17,spaceAfter=9,textColor=colors.HexColor('#20543D'),keepWithNext=True))
    styles.add(ParagraphStyle(name='TableClean',fontName='Helvetica',fontSize=8.3,leading=11,textColor=colors.HexColor('#20352A')))
    styles.add(ParagraphStyle(name='TableHeadClean',parent=styles['TableClean'],fontName='Helvetica-Bold',textColor=colors.white))
    styles.add(ParagraphStyle(name='CaptionClean',fontName='Helvetica-Oblique',fontSize=8.7,leading=12,spaceAfter=12,textColor=colors.HexColor('#64736A')))
    styles.add(ParagraphStyle(name='TitleClean',fontName='Helvetica-Bold',fontSize=35,leading=39,textColor=colors.HexColor('#173D2C'),spaceAfter=18))
    doc=SimpleDocTemplate(str(OUT),pagesize=(210*mm,297*mm),rightMargin=19*mm,leftMargin=19*mm,topMargin=20*mm,bottomMargin=24*mm,title='Banana Fiber Quality Detection - Working Proxy Models and Development Pipeline',author='Prepared for Monu Prakash Nagar')
    story=[Spacer(1,14*mm),Paragraph('APPLIED COMPUTER VISION / RESEARCH REPORT',styles['CaptionClean']),Paragraph('Banana Fiber<br/>Quality Detection',styles['TitleClean']),Paragraph('Working proxy models and a reproducible development pipeline',styles['SectionClean']),Spacer(1,5*mm),Paragraph('Prepared for <b>Monu Prakash Nagar</b><br/>Roll number <b>24118066</b><br/>29 November 2026',styles['BodyClean']),Spacer(1,8*mm)]
    box=Table([[Paragraph('<b>Demonstrated:</b> fitted wood and carpet anomaly detection, complete dataset, held-out evaluation and a working local app.<br/><br/><b>Research boundary:</b> banana-fiber grades and physical properties have not been trained or validated.',styles['BodyClean'])]],colWidths=[172*mm])
    box.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#EAF0DF')),('BOX',(0,0),(-1,-1),.6,colors.HexColor('#BCCDAD')),('LEFTPADDING',(0,0),(-1,-1),14),('RIGHTPADDING',(0,0),(-1,-1),14),('TOPPADDING',(0,0),(-1,-1),14),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.extend([box,Spacer(1,11*mm)])
    story.append(Paragraph('Measured held-out image AUROC',styles['CaptionClean']))
    metrics=Table([[Paragraph('<b>99.47%</b><br/>Wood / plant-based texture',styles['SectionClean']),Paragraph('<b>95.79%</b><br/>Carpet / textile surface',styles['SectionClean'])]],colWidths=[86*mm,86*mm]);story.extend([metrics,Spacer(1,8*mm),Paragraph('Source and executable instructions:<br/>https://github.com/brolydas/quality-detection',styles['BodyClean']),PageBreak()])
    lines=(ROOT/'docs/REPORT.md').read_text().splitlines();i=0;started=False
    while i<len(lines):
        line=lines[i].strip()
        if line.startswith('## 1.'):
            started=True
        if not started:i+=1;continue
        if not line:i+=1;continue
        if line.startswith('## '):
            story.append(Paragraph(inline(line[3:]),styles['SectionClean']));i+=1;continue
        if line.startswith('|'):
            table=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',c) for c in row):table.append(row)
                i+=1
            columns=len(table[0]);widths=[172*mm/columns]*columns
            if columns==3:widths=[55*mm,53*mm,64*mm]
            if columns==6:widths=[32*mm,28*mm,30*mm,26*mm,31*mm,25*mm]
            if columns==5:widths=[49*mm]+[30.75*mm]*4
            wrapped=[[Paragraph(inline(c),styles['TableHeadClean'] if r==0 else styles['TableClean']) for c in row] for r,row in enumerate(table)]
            t=Table(wrapped,colWidths=widths,repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#285A41')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F0F3EB'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D4DDD4')),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.extend([t,Spacer(1,10)]);continue
        if line.startswith('!['):
            match=re.match(r'!\[(.*?)\]\((.*?)\)',line);caption,relative=match.groups();p=(ROOT/'docs'/relative).resolve()
            with Image.open(p) as im:
                width,height=im.size
                if p.name=='examples.png':
                    rows=7;chosen=[0,4,6];slices=[im.crop((0,int(height*r/rows),width,int(height*(r+1)/rows))) for r in chosen]
                    cropped=Image.new('RGB',(width,sum(x.height for x in slices)),'white');y=0
                    for crop in slices:cropped.paste(crop,(0,y));y+=crop.height
                    p=ROOT/'reports/wood/report_examples.png';cropped.save(p);width,height=cropped.size
            maxw,maxh=172*mm,185*mm;factor=min(maxw/width,maxh/height)
            picture=RLImage(str(p),width=width*factor,height=height*factor)
            story.append(KeepTogether([picture,Spacer(1,5),Paragraph(inline(caption)+' (full-resolution figure and all test predictions are included in the repository).',styles['CaptionClean'])]));i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('## ','|','![')):
            paragraph.append(lines[i].strip());i+=1
        story.append(Paragraph(inline(' '.join(paragraph)),styles['BodyClean']))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(OUT)

if __name__=='__main__':main()
