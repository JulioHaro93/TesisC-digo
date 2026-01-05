
from ete3 import Tree, TreeStyle, TextFace, NodeStyle

# --- 1. Árbol basado en tu clave ---
newick = """
(
    (
        (Ephemeridae,Polymitarcyidae)E1,
        Euthyplociidae
    )E0,
    (
        (
            Caenidae,Leptohyphidae
        )C0,
        (
            Isonychiidae,Oligoneuriidae
        )I0,
        (
            Heptageniidae,
            (
                Baetidae,Leptophlebiidae
            )B0
        )H0
    )N0
);
"""

# --- 2. Sinapomorfías reales según Flowers (2010) ---
synapomorphies = {
    "Ephemeridae": [
        "Mandíbulas con colmillos prominentes",
        "Tarsos anteriores excavadores",
        "Ninfas fosoriales"
    ],
    "Polymitarcyidae": [
        "Mandíbulas con colmillos divergentes",
        "Ninfas excavadoras"
    ],
    "Euthyplociidae": [
        "Mandíbulas sin colmillos modificados"
    ],
    "Caenidae": [
        "Branquias operculares cuadradas en S2",
        "Cuerpo compacto"
    ],
    "Leptohyphidae": [
        "Branquias operculares ovales",
        "Ninfas pequeñas"
    ],
    "Isonychiidae": [
        "Sedas largas en tibia anterior",
        "Tres filamentos caudales"
    ],
    "Oligoneuriidae": [
        "Patas posteriores modificadas para nadar"
    ],
    "Heptageniidae": [
        "Cuerpo muy aplanado",
        "Cabeza en forma de escudo"
    ],
    "Baetidae": [
        "Clípeo separado por sutura",
        "Branquias ovaladas"
    ],
    "Leptophlebiidae": [
        "Clípeo fusionado",
        "Branquias bifurcadas"
    ]
}

# --- 3. Construir árbol ---
t = Tree(newick, format=1)

# --- 4. Estética de nodos ---
for n in t.traverse():
    ns = NodeStyle()
    ns["size"] = 0
    ns["vt_line_width"] = 2
    ns["hz_line_width"] = 2
    ns["vt_line_color"] = "black"
    ns["hz_line_color"] = "black"
    n.set_style(ns)

# --- 5. Agregar sinapomorfías como caras (TextFace) ---
for leaf in t.iter_leaves():
    fam = leaf.name
    if fam in synapomorphies:
        description = "\n".join(synapomorphies[fam])
        face = TextFace(f"{fam}\n{description}", fsize=12)
        face.hz_align = True
        leaf.add_face(face, column=0, position="branch-right")

# --- 6. Configurar TreeStyle ---
ts = TreeStyle()
ts.show_leaf_name = False
ts.scale = 120
ts.title.add_face(TextFace("Cladograma de Ephemeroptera (según Flowers 2010)", fsize=16), column=0)

# --- 7. Exportar a PNG ---
t.render("cladograma_ephemeroptera.png", w=1200, tree_style=ts)
