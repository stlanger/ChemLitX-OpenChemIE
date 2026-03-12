import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

class Figure:
    def __init__(self):
        pass


    def _bbox_norm_to_xywh_px(self, bbox, W, H):
        """
        bbox is (x1, y1, x2, y2) in normalized [0..1] coordinates.
        Returns (x, y, w, h) in pixel coords, clipped to image bounds.
        """
        x1, y1, x2, y2 = bbox
        x1 = int(round(x1 * W))
        x2 = int(round(x2 * W))
        y1 = int(round(y1 * H))
        y2 = int(round(y2 * H))
        x1 = max(0, min(W - 1, x1))
        x2 = max(0, min(W, x2))
        y1 = max(0, min(H - 1, y1))
        y2 = max(0, min(H, y2))
        return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


    def _draw_bbox(self, ax, bbox, W, H, linewidth, color):
        x, y, w, h = self._bbox_norm_to_xywh_px(bbox, W, H) 
        rect = Rectangle((x, y), w, h, fill=False, linewidth=linewidth, color=color)
        ax.add_patch(rect)
        return (x, y, w, h)

    
    def show_full_figure(
        self,
        item,
        corefs=None,
        show_labels=True,
        label_field="smiles",
        max_labels=50,
        figsize=(12, 12),
        linewidth=2,
    ):
        """
        Visualize image with molecule and coreference bounding boxes overlaid.
        """        
        img = item["image"]
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
    
        H, W = img.shape[:2]
    
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(img)        
        ax.axis("off")
    
        mols = item.get("molecules", [])
        if corefs:
            for c in corefs["corefs"]:
                mol = None
                idt = None
                (x, y, w, h) = (None, None, None, None)
                for i in c:
                    obj = corefs["bboxes"][i]
                    if obj["category"] == "[Mol]":
                        mol = obj
                    elif obj["category"] == "[Idt]":
                        idt = obj
    
                    if mol:
                        bbox = mol.get("bbox")
                        if bbox is None:
                            continue
                        (x, y, w, h) = self._draw_bbox(ax, bbox, W, H, linewidth, "C0")
    
                    if idt:
                        bbox = idt.get("bbox")
                        if bbox is None:
                            continue
                        self._draw_bbox(ax, bbox, W, H, linewidth, "C1")
                
                if show_labels and i < max_labels:
                    label = mol.get(label_field, "")                    
                    # short label to avoid clutter
                    if isinstance(label, str) and len(label) > 28:
                        label = label[:25] + "…"                    
                    txt = f"{' '.join(idt['text'])}"
                    if label:
                        txt += f" --> {label}"                    
                    ax.text(
                        x,
                        max(0, y - 5),
                        txt,
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5),
                        va="bottom",
                        ha="left",
                    ) 
        else:
            for i, m in enumerate(mols):
                bbox = m.get("bbox")
                if bbox is None:
                    continue
                (x, y, w, h) = self._draw_bbox(ax, bbox, W, H, linewidth, "C2")                                
        
                if show_labels and i < max_labels:
                    label = m.get(label_field, "")                    
                    # short label to avoid clutter
                    if isinstance(label, str) and len(label) > 28:
                        label = label[:25] + "…"
                    txt = ""
                    if label:
                        txt += label                    
                    ax.text(
                        x,
                        max(0, y - 5),
                        txt,
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5),
                        va="bottom",
                        ha="left",
                    )
        plt.show()  


    def show_full_figure_reactions(self, data, reaction_idx=0, show_labels=True, linewidth=2):
        """
        Visualize image with reaction bounding boxes overlaid.
        """
        img = data["figure"]  # PIL.Image.Image
        W, H = img.size
    
        rxn = data["reactions"][reaction_idx]
    
        # buckets: name -> list of (bbox, label)
        items = []
    
        def add_items(key, label_fn):
            for obj in rxn.get(key, []) or []:
                bbox = obj.get("bbox", None)
                if bbox is None:
                    continue
                items.append((key, bbox, label_fn(obj)))
    
        add_items("reactants",  lambda o: f"{o.get('category','')} {o.get('smiles','')[:40]}")
        add_items("products",   lambda o: f"{o.get('category','')} {o.get('smiles','')[:40]}")
        add_items("conditions", lambda o: f"{o.get('category','')} {(' '.join(o.get('text',[])) if isinstance(o.get('text'),list) else o.get('text',''))[:40]}")
                    
        colors = {
            "reactants": "C0",
            "products": "C1",
            "conditions": "C2",
        }
    
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(img)
        ax.set_axis_off()
    
        for kind, bbox, label in items:
            # x, y, w, h = self._bbox_norm_to_xywh_px(bbox, W, H)
            (x, y, w, h) = self._draw_bbox(ax, bbox, W, H, linewidth, colors.get(kind, {"edgecolor": "C3"}))
            # rect = Rectangle(
            #     (x, y), w, h,
            #     fill=False,
            #     linewidth=linewidth,
            #     )
            # )
            # ax.add_patch(rect)
    
            if show_labels:
                ax.text(
                    x, max(0, y - 4),
                    f"{kind}: {label}",
                    fontsize=8,
                    va="bottom",
                    bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1),
                )
    
        plt.show()

    
    def show_molecule_gallery(self, data, page_index=0, ncols=4, max_items=24, figsize_per_cell=(3.2, 3.2),
        annotate=True,
    ):
        """
        Show cropped molecule images from OpenChemie output in a grid.
        Uses the already-cropped 'molecule["image"]' if present.
        """
        item = data[page_index]
        mols = item.get("molecules", [])
        if not mols:
            print("No molecules found.")
            return
    
        mols = mols[:max_items]
        n = len(mols)
        nrows = int(np.ceil(n / ncols))
    
        fig_w = figsize_per_cell[0] * ncols
        fig_h = figsize_per_cell[1] * nrows
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
        axes = np.array(axes).reshape(-1)
    
        for ax in axes[n:]:
            ax.axis("off")
    
        for i, (ax, m) in enumerate(zip(axes, mols)):
            crop = m.get("image", None)
            if crop is None:
                ax.axis("off")
                ax.set_title(f"{i}: <no crop>")
                continue
    
            crop = np.asarray(crop)
            if crop.dtype != np.uint8:
                crop = crop.astype(np.uint8)
    
            ax.imshow(crop)
            ax.axis("off")
    
            if annotate:
                smiles = m.get("smiles", "")
                score = m.get("score", "")
                if isinstance(smiles, str) and len(smiles) > 40:
                    smiles_short = smiles[:37] + "…"
                else:
                    smiles_short = smiles
                ax.set_title(f"{i} | s={score}\n{smiles_short}", fontsize=9)
    
        plt.tight_layout()
        plt.show()


    
    def show_one_molecule_on_page(self, data, page_index=0, mol_index=0, padding_px=10, figsize=(12, 9)):
        """
        Zoom into one molecule region on the page image (uses bbox on full page).
        """
        item = data[page_index]
        img = np.asarray(item["image"])
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
        H, W = img.shape[:2]
    
        m = item["molecules"][mol_index]
        bbox = m["bbox"]
        x, y, w, h = self._bbox_norm_to_xywh_px(bbox, W, H)
        x0 = max(0, x - padding_px)
        y0 = max(0, y - padding_px)
        x1 = min(W, x + w + padding_px)
        y1 = min(H, y + h + padding_px)
    
        crop = img[y0:y1, x0:x1]
    
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(crop)
        ax.axis("off")
        ax.set_title(f"Page {item.get('page', page_index)} | Molecule {mol_index}\n"
                     f"smiles={m.get('smiles','')} | score={m.get('score','')}")
        plt.show()


    # def show_fullfigure(self, item, linewidth=1, figsize=(8, 6)):
    #     img = np.asarray(item["image"])
    #     if img.dtype != np.uint8:
    #         img = img.astype(np.uint8)        

    #     H, W = img.shape[:2]
    #     fig, ax = plt.subplots(figsize=figsize)        

    #     for idx, m in enumerate(item["molecules"]):
    #         bbox = m["bbox"]
    #         x, y, w, h = self._bbox_norm_to_xywh_px(bbox, W, H)
    #         x = max(0, x)
    #         y = max(0, y)
    #         rect = Rectangle((x, y), w, h, fill=False, linewidth=linewidth, color="blue", label=str(idx))
    #         ax.add_patch(rect)
            
        
    #     ax.imshow(img)
    #     ax.axis("off")        
        
    #     plt.show()


    
    def show_molecule(self, item, mol_index=0, figsize=(4, 3)):        
        img = np.asarray(item["image"])
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
        H, W = img.shape[:2]
    
        m = item["molecules"][mol_index]
        bbox = m["bbox"]
        x, y, w, h = self._bbox_norm_to_xywh_px(bbox, W, H)
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(W, x + w)
        y1 = min(H, y + h)
    
        crop = img[y0:y1, x0:x1]        
    
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(crop)
        ax.axis("off")
        ax.set_title(f"smiles={m.get('smiles','')} | score={m.get('score','')}")
        plt.show()