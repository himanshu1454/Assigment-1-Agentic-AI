from reportlab.pdfgen import canvas

def create_dummy_pdf(filename):
    c = canvas.Canvas(filename)
    
    c.drawString(100, 800, "Climate Policy 2030")
    c.drawString(100, 780, "Objectives")
    c.drawString(100, 760, "The primary objective of this policy is to reduce carbon emissions by 50% by 2030.")
    c.drawString(100, 740, "We aim to achieve net zero by 2050.")
    
    c.drawString(100, 700, "Targets")
    c.drawString(100, 680, "1. Reduce greenhouse gas emissions by 50% compared to 2005 levels.")
    c.drawString(100, 660, "2. Increase renewable energy share to 80%.")
    
    c.drawString(100, 620, "Implementation Strategies")
    c.drawString(100, 600, "Mitigation strategies include phasing out coal and investing in solar.")
    c.drawString(100, 580, "Adaptation strategies involve building sea walls and drought-resistant crops.")
    
    c.drawString(100, 540, "Challenges")
    c.drawString(100, 520, "Funding gaps and political resistance are major implementation challenges.")
    
    c.save()
    print(f"Created {filename}")

if __name__ == "__main__":
    create_dummy_pdf("dummy_policy.pdf")
