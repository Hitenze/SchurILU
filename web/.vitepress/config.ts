import { katex } from "@mdit/plugin-katex";
import { type DefaultTheme, defineConfig } from "vitepress";

// GitHub Pages serves the site at https://hitenze.github.io/SchurILU/.
// Set SCHURILU_BASE=/ to preview it at the root.
const base = `/${(process.env.SCHURILU_BASE ?? "SchurILU").replace(/^\/+|\/+$/g, "")}/`.replace(
    /^\/\/$/,
    "/",
);
const repository = "https://github.com/Hitenze/SchurILU";

type Page = [text: string, link: string];

function group(text: string, pages: Page[], collapsed = false): DefaultTheme.SidebarItem {
    return { text, collapsed, items: pages.map(([text, link]) => ({ text, link })) };
}

const guide: Page[] = [
    ["Overview", "/guide/"],
    ["Getting started", "/guide/getting-started/"],
    ["Kernels, data types and inputs", "/guide/backends/"],
    ["Using several CPU threads", "/guide/parallel/"],
    ["Kernel matrices", "/guide/kernel-matrices/"],
    ["Choosing a preconditioner", "/guide/choosing-a-preconditioner/"],
];

const primer: Page[] = [
    ["Sparse systems and Krylov methods", "/primer/"],
    ["Preconditioning", "/primer/preconditioning/"],
    ["Incomplete factorizations", "/primer/incomplete-factorizations/"],
    ["Orderings and fill", "/primer/orderings/"],
    ["Schur complements", "/primer/schur-complements/"],
    ["Multilevel methods", "/primer/multilevel-methods/"],
];

const methods: Page[] = [
    ["Overview", "/methods/"],
    ["ILU(0) and MILU(0)", "/methods/ilu0/"],
    ["ILU(k)", "/methods/iluk/"],
    ["ILUT", "/methods/ilut/"],
    ["Crout ILU (ILUC)", "/methods/iluc/"],
    ["ILUTP", "/methods/ilutp/"],
    ["Partial ILU and two-level solves", "/methods/partial-ilu/"],
    ["ARMS", "/methods/arms/"],
    ["GeMSLR", "/methods/gemslr/"],
    ["FSAI(0)", "/methods/fsai0/"],
    ["SuperLU", "/methods/superlu/"],
];

const solvers: Page[] = [
    ["Overview", "/solvers/"],
    ["FGMRES", "/solvers/fgmres/"],
    ["Conjugate gradients", "/solvers/pcg/"],
    ["Several right-hand sides", "/solvers/block/"],
    ["Eigenvalue estimates", "/solvers/eigenvalues/"],
    ["Eigenpairs and spectral intervals", "/solvers/spectrum/"],
];

const orderings: Page[] = [
    ["Overview", "/orderings/"],
    ["Reverse Cuthill–McKee", "/orderings/rcm/"],
    ["Approximate minimum degree", "/orderings/amd/"],
    ["Nested dissection", "/orderings/nested-dissection/"],
    ["ddPQ", "/orderings/ddpq/"],
    ["Graph partitioning", "/orderings/partitioning/"],
];

const reference: Page[] = [
    ["Python API", "/reference/api/"],
    ["Bibliography", "/reference/bibliography/"],
    ["License", "/reference/license/"],
];

export default defineConfig({
    srcDir: "src",
    base,
    cleanUrls: true,
    title: "SchurILU",
    description:
        "Sparse preconditioners, Krylov methods, eigenvalue solvers and kernel matrices in Python and C++.",
    lang: "en-US",
    lastUpdated: true,
    head: [["link", { rel: "icon", href: `${base}logo.svg`, type: "image/svg+xml" }]],
    markdown: {
        math: false,
        config(md) {
            md.use(katex);
        },
    },
    themeConfig: {
        logo: "/logo.svg",
        nav: [
            { text: "Guide", link: "/guide/", activeMatch: "^/guide/" },
            { text: "Primer", link: "/primer/", activeMatch: "^/primer/" },
            {
                text: "Methods",
                activeMatch: "^/(methods|solvers|orderings)/",
                items: [
                    { text: "Preconditioners", link: "/methods/" },
                    { text: "Krylov solvers", link: "/solvers/" },
                    { text: "Orderings and partitioning", link: "/orderings/" },
                ],
            },
            { text: "API", link: "/reference/api/", activeMatch: "^/reference/" },
        ],
        sidebar: [
            group("Guide", guide),
            group("Primer", primer),
            group("Preconditioners", methods),
            group("Krylov solvers", solvers),
            group("Orderings and partitioning", orderings),
            group("Reference", reference),
        ],
        outline: [2, 3],
        search: { provider: "local" },
        socialLinks: [{ icon: "github", link: repository }],
        editLink: {
            pattern: `${repository}/edit/main/web/src/:path`,
            text: "Edit this page on GitHub",
        },
        footer: {
            message:
                'MIT and LGPL-2.1-only. See <a href="' +
                `${base}reference/license/">License</a>.`,
        },
    },
});
