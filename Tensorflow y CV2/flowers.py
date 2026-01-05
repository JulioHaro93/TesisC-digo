characters = {
    "Mandibular tusks": {
        "Ephemeridae": 1,
        "Polymitarcyidae": 1,
        "Euthyplociidae": 0,
        "Caenidae": 0,
        "Leptohyphidae": 0,
        "Isonychiidae": 0,
        "Oligoneuriidae": 0,
        "Heptageniidae": 0,
        "Baetidae": 0,
        "Leptophlebiidae": 0
    },
    "Operculate gills (S2)": {
        "Ephemeridae": 0,
        "Polymitarcyidae": 0,
        "Euthyplociidae": 0,
        "Caenidae": 1,
        "Leptohyphidae": 1,
        "Isonychiidae": 0,
        "Oligoneuriidae": 0,
        "Heptageniidae": 0,
        "Baetidae": 0,
        "Leptophlebiidae": 0
    },
    "Swimming setae on forelegs": {
        "Isonychiidae": 1,
        "Ephemeridae": 0,
        "Polymitarcyidae": 0,
        "Euthyplociidae": 0,
        "Caenidae": 0,
        "Leptohyphidae": 0,
        "Oligoneuriidae": 0,
        "Heptageniidae": 0,
        "Baetidae": 0,
        "Leptophlebiidae": 0
    },
    "Flattened body & shield-like head": {
        "Heptageniidae": 1,
        "Ephemeridae": 0,
        "Polymitarcyidae": 0,
        "Euthyplociidae": 0,
        "Caenidae": 0,
        "Leptohyphidae": 0,
        "Isonychiidae": 0,
        "Oligoneuriidae": 0,
        "Baetidae": 0,
        "Leptophlebiidae": 0
    },
    "Clypeus-frontal suture absent": {
        "Baetidae": 1,  # tiene la sutura
        "Leptophlebiidae": 0, # no la tiene, fusionado
    }
}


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


from ete3 import Tree, TreeStyle, TextFace, NodeStyle

# ---------- 1. Árbol ----------
t = Tree(newick, format=1)

# ---------- 2. Colores por clados (estilo biológico) ----------
clade_colors = {
    "Ephemeridae": "#8B0000",
    "Polymitarcyidae": "#A52A2A",
    "Euthyplociidae": "#CD5C5C",

    "Caenidae": "#006400",
    "Leptohyphidae": "#228B22",

    "Isonychiidae": "#00008B",
    "Oligoneuriidae": "#4169E1",

    "Heptageniidae": "#8B4513",
    "Baetidae": "#DAA520",
    "Leptophlebiidae": "#8B008B"
}

# ---------- 3. Aplicar estilo a hojas ----------
for leaf in t.iter_leaves():
    ns = NodeStyle()
    ns["fgcolor"] = clade_colors.get(leaf.name, "black")
    ns["size"] = 10
    leaf.set_style(ns)

# ---------- 4. Función para detectar sinapomorfías automáticas ----------
def infer_synapomorphies(node, matrix):
    leaves = [l.name for l in node.iter_leaves()]
    syns = []

    for character, values in matrix.items():
        states = {values.get(lf) for lf in leaves if lf in values}
        if len(states) == 1:  # Todos comparten el carácter
            if list(states)[0] == 1:
                syns.append(character)

    return syns

# ---------- 5. Agregar sinapomorfías a nodos internos ----------
for n in t.traverse():
    if not n.is_leaf():
        syns = infer_synapomorphies(n, characters)
        if syns:
            txt = "\n".join(syns)
            face = TextFace(txt, fsize=10, fgcolor="black")
            n.add_face(face, column=0, position="branch-top")

# ---------- 6. TreeStyle biológico ----------
ts = TreeStyle()
ts.show_leaf_name = True
ts.show_branch_length = False
ts.show_branch_support = False
ts.mode = "c"  # Cladograma clásico
ts.scale = 200

# Título elegante
ts.title.add_face(
    TextFace("Cladograma morfológico de Ephemeroptera (Flowers 2010)", fsize=20),
    column=0
)

# ---------- 7. Exportar a PNG ----------
t.render("cladograma_ephemeroptera_biologico.png", w=1600, units="px", tree_style=ts)
