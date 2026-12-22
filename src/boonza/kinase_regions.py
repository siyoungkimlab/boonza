"""The well-known segments of a protein kinase domain, found from the sequence.

    from boonza.kinase_regions import find_kinases, kinase_regions
    find_kinases("...GQGSFG...VAIK...HRDLKPEN...DFG...APE...")
    kinase_regions(system)                        # the same, as residue indices

Each domain found is a dict: ``like`` (the reference kinase it reads most like),
``score`` (that alignment's) and ``regions``, by key (:data:`REGIONS`):

    gly          the glycine-rich loop (P-loop), GxGxxG, over the phosphates
    lys          the lysine of strand 3 (VAIK) that holds the ATP phosphates
    alphac       helix C, whose glutamate pairs with that lysine when the kinase is active
    gatekeeper   the residue at the back of the ATP pocket, before the hinge
    hinge        the three residues after it, whose backbone binds the adenine
    catalytic    the catalytic loop, HRDxxxxN
    dfg          the DFG motif, in or out
    aloop        the activation loop, from after DFG to APE

The catalytic loop, DFG and APE are conserved enough to be read as patterns (the
first two are :mod:`boonza.kinase`'s, which names the state these residues are in).  The
N-lobe is not (the gatekeeper stands 43 to 70 residues before the catalytic
aspartate), so it is aligned to the N-lobes of 49 human kinases whose lysine,
glutamate and gatekeeper are known, and the best match's are carried over.  Found
from the other 48, 48 of the 49 have their gatekeeper right.  Typical protein
kinases only: the atypical ones (PI3K-like, alpha kinases) have none of these motifs.
"""

from __future__ import annotations

import re

from .kinase import _CATALYTIC_LOOP, _DFG

#: (key, name) of each segment, in the order they come along the chain
REGIONS = (("gly", "Gly-rich loop"), ("lys", "β3 lysine"), ("alphac", "αC helix"),
           ("gatekeeper", "gatekeeper"), ("hinge", "hinge"), ("catalytic", "catalytic loop (HRD)"),
           ("dfg", "DFG motif"), ("aloop", "activation loop"))  # fmt: skip

_APE = re.compile(r"(?=[APSG][PLWI]E)")
_GLY = re.compile(r"(?=G.G..[GASTK])")
_MIN_SCORE = 60.0  # of the N-lobe alignment; the weakest true one of the 49 scores 116

# name, then where its N-lobe (below, to the end of the catalytic loop) has the first
# glycine of the loop, the lysine, the glutamate and the gatekeeper.  Human, from UniProt.
_REFERENCES = (
    (
        "PRKACA",
        8,
        30,
        49,
        78,
        "QFERIKTLGTGSFGRVMLVKHKETGNHYAMKILDKQKVVKLKQIEHTLNEKRILQAVNFPFLVKLEFSFKDNSNLYMVMEYVPGGEMF"
        "SHLRRIGRFSEPHARFYAAQIVLTFEYLHSLDLIYRDLKPEN",
    ),
    (
        "CDK2",
        8,
        30,
        48,
        77,
        "NFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVFEFLHQDLKKF"
        "MDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQN",
    ),
    (
        "EGFR",
        8,
        34,
        51,
        79,
        "EFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCL"
        "LDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARN",
    ),
    (
        "ABL1",
        8,
        30,
        45,
        74,
        "DITMKHKLGGGQYGEVYEGVWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHPNLVQLLGVCTREPPFYIITEFMTYGNLLDYLR"
        "ECNRQEVNAVVLLYMATQISSAMEYLEKKNFIHRDLAARN",
    ),
    (
        "MAPK14",
        8,
        30,
        48,
        83,
        "RYQNLSPVGSGAYGSVCAAFDTKTGLRVAVKKLSRPFQSIIHAKRTYRELRLLKHMKHENVIGLLDVFTPARSLEEFNDVYLVTHLMG"
        "ADLNNIVKCQKLTDDHVQFLIYQILRGLKYIHSADIIHRDLKPSN",
    ),
    (
        "INSR",
        8,
        35,
        52,
        81,
        "KITLLRELGQGSFGMVYEGNARDIIKGEAETRVAVKTVNESASLRERIEFLNEASVMKGFTCHHVVRLLGVVSKGQPTLVVMELMAHG"
        "DLKSYLRSLRPEAENNPGRPPPTLQEMIQMAAEIADGMAYLNAKKFVHRDLAARN",
    ),
    (
        "MAPK1",
        8,
        30,
        47,
        81,
        "RYTNLSYIGEGAYGMVCSAYDNVNKVRVAIKKISPFEHQTYCQRTLREIKILLRFRHENIIGINDIIRAPTIEQMKDVYIVQDLMETD"
        "LYKLLKTQHLSNDHICYFLYQILRGLKYIHSANVLHRDLKPSN",
    ),
    (
        "AURKA",
        8,
        30,
        49,
        78,
        "DFEIGRPLGKGKFGNVYLAREKQSKFILALKVLFKAQLEKAGVEHQLRREVEIQSHLRHPNILRLYGYFHDATRVYLILEYAPLGTVY"
        "RELQKLSKFDEQRTATYITELANALSYCHSKRVIHRDIKPEN",
    ),
    (
        "BRAF",
        8,
        27,
        45,
        73,
        "QITVGQRIGSGSFGTVYKGKWHGDVAVKMLNVTAPTPQQLQAFKNEVGVLRKTRHVNILLFMGYSTKPQLAIVTQWCEGSSLYHHLHI"
        "IETKFEMIKLIDIARQTAQGMDYLHAKSIIHRDLKSNN",
    ),
    (
        "MAP2K1",
        8,
        30,
        47,
        76,
        "DFEKISELGAGNGGVVFKVSHKPSGLVMARKLIHLEIKPAIRNQIIRELQVLHECNSPYIVGFYGAFYSDGEISICMEHMDGGSLDQV"
        "LKKAGRIPEQILGKVSIAVIKGLTYLREKHKIMHRDVKPSN",
    ),
    (
        "JAK2",
        8,
        34,
        50,
        81,
        "HLKFLQQLGKGNFGSVEMCRYDPLQDNTGEVVAVKKLQHSTEEHLRDFEREIEILKSLQHDNIVKYKGVCYSAGRRNLKLIMEYLPYG"
        "SLRDYLQKHKERIDHIKLLQYTSQICKGMEYLGTKRYIHRDLATRN",
    ),
    (
        "SRC",
        8,
        29,
        44,
        72,
        "SLRLEVKLGQGCFGEVWMGTWNGTTRVAIKTLKPGTMSPEAFLQEAQVMKKLRHEKLVQLYAVVSEEPIYIVTEYMSKGSLLDFLKGE"
        "TGKYLRLPQLVDMAAQIASGMAYVERMNYVHRDLRAAN",
    ),
    (
        "CHEK1",
        8,
        30,
        47,
        76,
        "DWDLVQTLGEGAYGEVQLAVNRVTEEAVAVKIVDMKRAVDCPENIKKEICINKMLNHENVVKFYGHRREGNIQYLFLEYCSGGELFDR"
        "IEPDIGMPEPDAQRFFHQLMAGVVYLHGIGITHRDIKPEN",
    ),
    (
        "PIM1",
        8,
        30,
        52,
        83,
        "QYQVGPLLGSGGFGSVYSGIRVSDNLPVAIKHVEKDRISDWGELPNGTRVPMEVVLLKKVSSGFSGVIRLLDWFERPDSFVLILERPE"
        "PVQDLFDFITERGALQEELARSFFWQVLEAVRHCHNCGVLHRDIKDEN",
    ),
    (
        "KIT",
        8,
        35,
        52,
        82,
        "RLSFGKTLGAGAFGKVVEATAYGLIKSDAAMTVAVKMLKPSAHLTEREALMSELKVLSYLGNHMNIVNLLGACTIGGPTLVITEYCCY"
        "GDLLNFLRRKRDSFICSKQEDHAEAALYKNLLHSKESSCSDSTNEYMDMKPGVSYVVPTKADKRRSVRIGSYIERDVTPAIMEDDELA"
        "LDLEDLLSFSYQVAKGMAFLASKNCIHRDLAARN",
    ),
    (
        "KDR",
        8,
        35,
        52,
        83,
        "RLKLGKPLGRGAFGQVIEADAFGIDKTATCRTVAVKMLKEGATHSEHRALMSELKILIHIGHHLNVVNLLGACTKPGGPLMVIVEFCK"
        "FGNLSTYLRSKRNEFVPYKTKGARFRQGKDYVGAIPVDLKRRLDSITSSQSSASSGFVEEKSLSDVEEEEAPEDLYKDFLTLEHLICY"
        "SFQVAKGMEFLASRKCIHRDLAARN",
    ),
    (
        "MET",
        8,
        33,
        50,
        80,
        "IVHFNEVIGRGHFGCVYHGTLLDNDGKKIHCAVKSLNRITDIGEVSQFLTEGIIMKDFSHPNVLSLLGICLRSEGSPLVVLPYMKHGD"
        "LRNFIRNETHNPTVKDLIGFGLQVAKGMKYLASKKFVHRDLAARN",
    ),
    (
        "FGFR1",
        8,
        37,
        54,
        84,
        "RLVLGKPLGEGCFGQVVLAEAIGLDKDKPNRVTKVAVKMLKSDATEKDLSDLISEMEMMKMIGKHKNIINLLGACTQDGPLYVIVEYA"
        "SKGNLREYLQARRPPGLEYCYNPSHNPEEQLSSKDLVSCAYQVARGMEYLASKKCIHRDLAARN",
    ),
    (
        "BTK",
        8,
        29,
        44,
        73,
        "DLTFLKELGTGQFGVVKYGKWRGQYDVAIKMIKEGSMSEDEFIEEAKVMMNLSHEKLVQLYGVCTKQRPIFIITEYMANGCLLNYLRE"
        "MRHRFQTQQLLEMCKDVCEAMEYLESKQFLHRDLAARN",
    ),
    (
        "LCK",
        8,
        29,
        44,
        72,
        "TLKLVERLGAGQFGEVWMGYYNGHTKVAVKSLKQGSMSPDAFLAEANLMKQLQHQRLVRLYAVVTQEPIYIITEYMENGSLVDFLKTP"
        "SGIKLTINKLLDMAAQIAEGMAFIEERNYIHRDLRAAN",
    ),
    (
        "GSK3B",
        8,
        30,
        42,
        77,
        "SYTDTKVIGNGSFGVVYQAKLCDSGELVAIKKVLQDKRFKNRELQIMRKLDHCNIVRLRYFFYSSGEKKDEVYLNLVLDYVPETVYRV"
        "ARHYSRAKQTLPVIYVKLYMYQLFRSLAYIHSFGICHRDIKPQN",
    ),
    (
        "CSNK2A1",
        8,
        30,
        43,
        75,
        "DYQLVRKLGRGKYSEVFEAINITNNEKVVVKILKPVKKKKIKREIKILENLRGGPNIITLADIVKDPVSRTPALVFEHVNNTDFKQLY"
        "QTLTDYDIRFYMYEILKALDYCHSMGIMHRDVKPHN",
    ),
    (
        "PLK1",
        8,
        30,
        49,
        78,
        "RYVRGRFLGKGGFAKCFEISDADTKEVFAGKIVPKSLLLKPHQREKMSMEISIHRSLAHQHVVGFHGFFEDNDFVFVVLELCRRRSLL"
        "ELHKRRKALTEPEARYYLRQIVLGCQYLHRNRVIHRDLKLGN",
    ),
    (
        "AKT1",
        8,
        30,
        49,
        78,
        "EFEYLKLLGKGTFGKVILVKEKATGRYYAMKILKKEVIVAKDEVAHTLTENRVLQNSRHPFLTALKYSFQTHDRLCFVMEYANGGELF"
        "FHLSRERVFSEDRARFYGAEIVSALDYLHSEKNVVYRDLKLEN",
    ),
    (
        "ALK",
        8,
        35,
        52,
        81,
        "NITLIRGLGHGAFGEVYEGQVSGMPNDPSPLQVAVKTLPEVCSEQDELDFLMEALIISKFNHQNIVRCIGVSLQSLPRFILLELMAGG"
        "DLKSFLRETRPRPSQPSSLAMLDLLHVARDIACGCQYLEENHFIHRDIAARN",
    ),
    (
        "RET",
        8,
        35,
        52,
        81,
        "NLVLGKTLGEGEFGKVVKATAFHLKGRAGYTTVAVKMLKENASPSELRDLLSEFNVLKQVNHPHVIKLYGACSQDGPLLLIVEYAKYG"
        "SLRGFLRESRKVGPGYLGSGGSRNSSSLDHPDERALTMGDLISFAWQISQGMQYLAEMKLVHRDLAARN",
    ),
    (
        "PDGFRA",
        8,
        35,
        52,
        82,
        "GLVLGRVLGSGAFGKVVEGTAYGLSRSQPVMKVAVKMLKPTARSSEKQALMSELKIMTHLGPHLNIVNLLGACTKSGPIYIITEYCFY"
        "GDLVNYLHKNRDSFLSHHPEKPKKELDIFGLNPADESTRSYVILSFENNGDYMDMKQADTTQYVPMLERKEVSKYSDIQRSLYDRPAS"
        "YKKKSMLDSEVKNLLSDDNSEGLTLLDLLSFTYQVARGMEFLASKNCVHRDLAARN",
    ),
    (
        "FLT3",
        8,
        35,
        52,
        82,
        "NLEFGKVLGSGAFGKVMNATAYGISKTGVSIQVAVKMLKEKADSSEREALMSELKMMTQLGSHENIVNLLGACTLSGPIYLIFEYCCY"
        "GDLLNYLRSKREKFHRTWTEIFKEHNFSFYPTFQSHPNSSMPGSREVQIHPDSDQISGLHGNSFHSEDEIEYENQKRLEEEEDLNVLT"
        "FEDLLCFAYQVAKGMEFLEFKSCVHRDLAARN",
    ),
    (
        "NTRK1",
        8,
        35,
        51,
        80,
        "DIVLKWELGEGAFGKVFLAECHNLLPEQDKMLVAVKALKEASESARQDFQREAELLTMLQHQHIVRFFGVCTEGRPLLMVFEYMRHGD"
        "LNRFLRSHGPDAKLLAGGEDVAPGPLGLGQLLAVASQVAAGMVYLAGLHFVHRDLATRN",
    ),
    (
        "CDK4",
        8,
        30,
        51,
        88,
        "RYEPVAEIGVGAYGTVYKARDPHSGHFVALKSVRVPNGGGGGGGLPISTVREVALLRRLEAFEHPNVVRLMDVCATSRTDREIKVTLV"
        "FEHVDQDLRTYLDKAPPPGLPAETIKDLMRQFLRGLDFLHANCIVHRDLKPEN",
    ),
    (
        "CDK6",
        8,
        31,
        49,
        86,
        "QYECVAEIGEGAYGKVFKARDLKNGGRFVALKRVRVQTGEEGMPLSTIREVAVLRHLETFEHPNVVRLFDVCTVSRTDRETKLTLVFE"
        "HVDQDLTTYLDKVPEPGVPTETIKDMMFQLLRGLDFLHSHRVVHRDLKPQN",
    ),
    (
        "MAPK8",
        8,
        30,
        48,
        83,
        "RYQNLKPIGSGAQGIVCAAYDAILERNVAIKKLSRPFQNQTHAKRAYRELVLMKCVNHKNIIGLLNVFTPQKSLEEFQDVYIVMELMD"
        "ANLCQVIQMELDHERMSYLLYQMLCGIKHLHSAGIIHRDLKPSN",
    ),
    (
        "ERBB2",
        8,
        34,
        51,
        79,
        "ELRKVKVLGSGAFGTVYKGIWIPDGENVKIPVAIKVLRENTSPKANKEILDEAYVMAGVGSPYVSRLLGICLTSTVQLVTQLMPYGCL"
        "LDHVRENRGRLGSQDLLNWCMQIAKGMSYLEDVRLVHRDLAARN",
    ),
    (
        "AURKB",
        8,
        30,
        49,
        78,
        "DFEIGRPLGKGKFGNVYLAREKKSHFIVALKVLFKSQIEKEGVEHQLRREIEIQAHLHHPNILRLYNYFYDRRRIYLILEYAPRGELY"
        "KELQKSCTFDEQRTATIMEELADALMYCHGKKVIHRDIKPEN",
    ),
    (
        "JAK3",
        8,
        34,
        50,
        81,
        "HLKYISQLGKGNFGSVELCRYDPLGDNTGALVAVKQLQHSGPDQQRDFQREIQILKALHSDFIVKYRGVSYGPGRQSLRLVMEYLPSG"
        "CLRDFLQRHRARLDASRLLLYSSQICKGMEYLGSRRCVHRDLAARN",
    ),
    (
        "SYK",
        8,
        32,
        50,
        78,
        "LTLEDKELGSGNFGTVKKGYYQMKKVVKTVAVKILKNEANDPALKDELLAEANVMQQLDNPYIVRMIGICEAESWMLVMEMAELGPLN"
        "KYLQQNRHVKDKNIIELVHQVSMGMKYLEESNFVHRDLAARN",
    ),
    (
        "RAF1",
        8,
        27,
        45,
        73,
        "EVMLSTRIGSGSFGTVYKGKWHGDVAVKILKVVDPTPEQFQAFRNEVAVLRKTRHVNILLFMGYMTKDNLAIVTQWCEGSSLYKHLHV"
        "QETKFQMFQLIDIARQTAQGMDYLHAKNIIHRDMKSNN",
    ),
    (
        "IRAK4",
        8,
        28,
        48,
        77,
        "ISVGGNKMGEGGFGVVYKGYVNNTTVAVKKLAAMVDITTEELKQQFDQEIKVMAKCQHENLVELLGFSSDGDDLCLVYVYMPNGSLLD"
        "RLSCLDGTPPLSWHMRCKIAQGAANGINFLHENHHIHRDIKSAN",
    ),
    (
        "ROCK1",
        8,
        30,
        49,
        78,
        "DYEVVKVIGRGAFGEVQLVRHKSTRKVYAMKLLSKFEMIKRSDSAFFWEERDIMAFANSPWVVQLFYAFQDDRYLYMVMEYMPGGDLV"
        "NLMSNYDVPEKWARFYTAEVVLALDAIHSMGFIHRDVKPDN",
    ),
    (
        "CDK9",
        8,
        30,
        48,
        85,
        "KYEKLAKIGQGTFGEVFKARHRKTGQKVALKKVLMENEKEGFPITALREIKILQLLKHENVVNLIEICRTKASPYNRCKGSIYLVFDF"
        "CEHDLAGLLSNVLVKFTLSEIKRVMQMLLNGLYYIHRNKILHRDMKAAN",
    ),
    (
        "TTK",
        8,
        29,
        47,
        78,
        "IYSILKQIGSGGSSKVFQVLNEKKQIYAIKYVNLEEADNQTLDSYRNEIAYLNKLQQHSDKIIRLYDYEITDQYIYMVMECGNIDLNS"
        "WLKKKKSIDPWERKSYWKNMLEAVHTIHQHGIVHSDLKPAN",
    ),
    (
        "WEE1",
        8,
        30,
        48,
        78,
        "EFHELEKIGSGEFGSVFKCVKRLDGCIYAIKRSKKPLAGSVDEQNALREVYAHAVLGQHSHVVRYFSAWAEDDHMLIQNEYCNGGSLA"
        "DAISENYRIMSYFKEAELKDLLLQVGRGLRYIHSMSLVHMDIKPSN",
    ),
    (
        "MAPKAPK2",
        8,
        30,
        41,
        75,
        "YKVTSQVLGLGINGKVLQIFNKRTQEKFALKMLQDCPKARREVELHWRASQCPHIVRIVDVYENLYAGRKCLLIVMECLDGGELFSRI"
        "QDRGDQAFTEREASEIMKSIGEAIQYLHSINIAHRDVKPEN",
    ),
    (
        "STK11",
        8,
        30,
        50,
        81,
        "KYLMGDLLGEGSYGKVKEVLDSETLCRRAVKILKKKKLRRIPNGEANVKKEIQLLRRLRHKNVIQLVDVLYNEEKQKMYMVMEYCVCG"
        "MQEMLDSVPEKRFPVCQAHGYFCQLIDGLEYLHSQGIVHKDIKPGN",
    ),
    (
        "TGFBR1",
        8,
        28,
        43,
        76,
        "TIVLQESIGKGRFGEVWRGKWRGEEVAVKIFSSREERSWFREAEIYQTVMLRHENILGFIAADNKDNGTWTQLWLVSDYHEHGSLFDY"
        "LNRYTVTVEGMIKLALSTASGLAHLHMEIVGTQGKPAIAHRDLKSKN",
    ),
    (
        "ACVR1",
        8,
        28,
        35,
        76,
        "QITLLECVGKGRYGEVWRGSWQGENVAVKIFSSRDEKSWFRETELYNTVMLRHENILGFIASDMTSRHSSTQLWLITHYHEMGSLYDY"
        "LQLTTLDTVSCLRIVLSIASGLAHLHIEIFGTQGKPAIAHRDLKSKN",
    ),
    (
        "RIPK1",
        8,
        29,
        47,
        76,
        "DFLESAELDSGGFGKVSLCFHRTQGLMIMKTVYKGPNCIEHNEALLEEAKMMNRLRHSRVVKLLGVIIEEGKYSLVMEYMEKGNLMHV"
        "LKAEMSTPLSVKGRIILEIIEGMCYLHGKGVIHKDLKPEN",
    ),
    (
        "DDR1",
        8,
        46,
        63,
        92,
        "RLRFKEKLGEGQFGEVHLCEVDSPQDLVSLDFPLNVRKGHPLLVAVKILRPDATKNARNDFLKEVKIMSRLKDPNIIRLLGVCVQDDP"
        "LCMITDYMENGDLNQFLSAHQLEDKAAEGAPGDGQAAQGPTISYPMLLHVAAQIASGMRYLATLNFVHRDLATRN",
    ),
    (
        "EPHA2",
        8,
        34,
        51,
        80,
        "CVTRQKVIGAGEFGEVYKGMLKTSSGKKEVPVAIKTLKAGYTEKQRVDFLGEAGIMGQFSHHNIIRLEGVISKYKPMMIITEYMENGA"
        "LDKFLREKDGEFSVLQLVGMLRGIAAGMKYLANMNYVHRDLAARN",
    ),
)


def _first(pattern, s, lo, hi):
    """Where the pattern first matches in s[lo:hi], else None."""
    m = pattern.search(s, max(lo, 0), max(hi, 0))
    return m.start() if m else None


def _nlobe(s, h):
    """The N-lobe's landmarks before the catalytic loop at h: (reference, score, {name: index})."""
    from .sequence import align_sequences

    lo = max(0, h - 280)
    q = s[lo : h + 8]
    best = None
    for name, gly, k, e, gk, ref in _REFERENCES:
        a = align_sequences(q, ref, mode="local")
        if best is None or a.score > best[0]:
            best = (a.score, name, a.pairs, (gly, k, e, gk))
    score, name, pairs, marks = best
    at = {int(j): int(i) + lo for i, j in pairs.tolist()}
    names = ("gly", "lys", "glu", "gatekeeper")
    return name, float(score), {n: at.get(x) for n, x in zip(names, marks, strict=True)}


def find_kinases(sequence: str, ss=None) -> list[dict]:
    """The kinase domains of a one-letter sequence, each with its segments as (start, stop).

    ``ss``: one secondary-structure letter per residue ("H" a helix), which gives helix C
    its real ends; without it the helix is taken as six residues either side of its
    glutamate.
    """
    s = sequence.upper()
    out = []
    for m in _CATALYTIC_LOOP.finditer(s):
        h = m.start()
        d = h + 2
        f = _first(_DFG, s, d + 14, d + 41)
        if f is None:
            continue
        regions = {"catalytic": (h, h + 8), "dfg": (f, f + 3)}
        ape = _first(_APE, s, f + 15, f + 41)
        if ape is not None:
            regions["aloop"] = (f + 3, ape + 3)
        like, score, at = _nlobe(s, h)
        if score < _MIN_SCORE:  # no N-lobe (a fragment): the C-lobe's motifs must all be there
            if ape is None:
                continue
            like = None
        else:
            k, e, gk, g = at["lys"], at["glu"], at["gatekeeper"], at["gly"]
            if k is not None and s[k] != "K":  # an arginine or a pseudokinase's: not marked
                k = next((x for x in (k - 1, k + 1) if 0 <= x < len(s) and s[x] == "K"), None)
            if k is not None:
                regions["lys"] = (k, k + 1)
            end = k if k is not None else (g or 0) + 8
            near = [x.start() for x in _GLY.finditer(s, max(0, end - 34), end)]
            if near:
                g = min(near, key=lambda x: abs(x - g)) if g is not None else near[-1]
            if g is not None:
                regions["gly"] = (g, g + 6)
            if e is not None:
                a, b = e - 6, e + 7
                if ss is not None and ss[e] == "H":
                    a = b = e
                    while a > e - 12 and a > 0 and ss[a - 1] == "H":
                        a -= 1
                    while b < e + 9 and b < len(s) and ss[b] == "H":
                        b += 1
                regions["alphac"] = (max(a, 0), min(b, len(s)))
            if gk is not None and gk < h:
                regions["gatekeeper"] = (gk, gk + 1)
                regions["hinge"] = (gk + 1, min(gk + 4, h))
        regions = {key: regions[key] for key, _ in REGIONS if key in regions}
        out.append({"like": like, "score": score, "regions": regions})
    return out


def kinase_regions(system, chain=None, ss=None) -> list[dict]:
    """The kinase domains of a System's chains (or of one chain, by index).

    As :func:`find_kinases`, with ``chain`` (its index) and each segment the indices of
    its residues.  A residue the sequence leaves out (a phosphorylated one in the
    activation loop) is still part of the segment it stands in.  ``ss``: a letter per
    residue of the system.
    """
    from .matchmaker import chain_sequence

    out = []
    for c in range(system.nchains) if chain is None else [int(chain)]:
        letters, keep, _ = chain_sequence(system, c)
        if len(letters) < 40:
            continue
        keep = [int(r) for r in keep]
        found = find_kinases(letters, None if ss is None else [ss[r] for r in keep])
        if not found:
            continue
        rank = {int(r): k for k, r in enumerate(system.chain_residues(c))}
        order = sorted(rank, key=rank.get)
        for dom in found:
            dom["chain"] = c
            dom["regions"] = {key: order[rank[keep[a]] : rank[keep[b - 1]] + 1]
                              for key, (a, b) in dom["regions"].items() if b > a}  # fmt: skip
            out.append(dom)
    return out
