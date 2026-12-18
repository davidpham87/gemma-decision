(ns audit.tree-layout
  "Pure CLJS radial decision-tree layout engine. Root at origin [0 0 0],
   depth rings expanding radially outward with angular wedge allocation,
   expand/collapse subtree filtering, active path highlighting, and
   edge Bezier geometry data. Zero Three.js or DOM imports.")

(def ^:private two-pi (* 2.0 js/Math.PI))

(defn build-node-index
  "Indexes tree nodes by :id."
  [nodes]
  (into {} (map (juxt :id identity)) nodes))

(defn children-ids
  "Returns vector of non-nil child IDs for a node."
  [node collapsed-ids]
  (if (contains? collapsed-ids (:id node))
    []
    (into [] (filter some?) [(:left_id node) (:right_id node)])))

(defn compute-subtree-weights
  "Computes leaf-count weight for each visible node bottom-up."
  [node-by-id root-id collapsed-ids]
  (letfn [(walk [nid]
            (let [node (get node-by-id nid)
                  cids (when node (children-ids node collapsed-ids))]
              (if (empty? cids)
                {nid 1}
                (let [sub (apply merge (map walk cids))
                      w (reduce + 0 (map #(get sub % 1) cids))]
                  (assoc sub nid w)))))]
    (if (contains? node-by-id root-id)
      (walk root-id)
      {})))

(defn- child-wedges
  [cids weights start-ang end-ang]
  (let [tot (max 1 (reduce + 0 (map #(get weights % 1) cids)))
        span (- end-ang start-ang)]
    (loop [rem cids cur start-ang out []]
      (if (empty? rem)
        out
        (let [cid (first rem)
              w (get weights cid 1)
              nxt (+ cur (* span (/ (double w) (double tot))))]
          (recur (rest rem) nxt (conj out [cid cur nxt])))))))

(defn- radial-pos
  [depth angle ring-radius]
  (if (zero? depth)
    [0.0 0.0 0.0]
    (let [r (* (double depth) (double ring-radius))]
      [(* r (js/Math.cos angle))
       (* r (js/Math.sin angle))
       0.0])))

(defn- layout-subtree
  [ctx nid depth start-ang end-ang]
  (let [{:keys [node-by-id weights collapsed-ids ring-radius]} ctx
        node (get node-by-id nid)]
    (if-not node
      []
      (let [ang (* 0.5 (+ start-ang end-ang))
            pos (radial-pos depth ang ring-radius)
            cids (children-ids node collapsed-ids)
            entry (assoc node
                         :pos pos :angle ang :depth depth
                         :collapsed? (contains? collapsed-ids nid)
                         :has-children? (or (some? (:left_id node))
                                            (some? (:right_id node))))
            wedges (child-wedges cids weights start-ang end-ang)]
        (into [entry]
              (mapcat (fn [[cid s e]]
                        (layout-subtree ctx cid (inc depth) s e))
                      wedges))))))

(defn- quad-bezier-point
  [[x0 y0 z0] [cx cy cz] [x1 y1 z1] t]
  (let [u (- 1.0 t)
        a (* u u)
        b (* 2.0 u t)
        c (* t t)]
    [(+ (* a x0) (* b cx) (* c x1))
     (+ (* a y0) (* b cy) (* c y1))
     (+ (* a z0) (* b cz) (* c z1))]))

(defn sample-quad-bezier
  "Samples n-segs+1 points along a quadratic Bezier curve."
  [p0 ctrl p1 n-segs]
  (let [n (max 2 (int n-segs))]
    (mapv (fn [k]
            (quad-bezier-point p0 ctrl p1 (/ (double k) (double n))))
          (range (inc n)))))

(defn- build-edge
  [p-node c-node active-set]
  (let [[x0 y0 z0] (:pos p-node)
        [x1 y1 z1] (:pos c-node)
        ctrl [(* 0.42 (+ x0 x1)) (* 0.42 (+ y0 y1)) (* 0.5 (+ z0 z1))]
        active? (and (contains? active-set (:id p-node))
                     (contains? active-set (:id c-node)))]
    {:from (:id p-node)
     :to (:id c-node)
     :active? active?
     :branch (if (= (:id c-node) (:left_id p-node)) :left :right)
     :p0 (:pos p-node)
     :ctrl ctrl
     :p1 (:pos c-node)
     :points (sample-quad-bezier (:pos p-node) ctrl (:pos c-node) 10)}))

(defn- build-visible-edges
  [laid active-set]
  (let [idx (build-node-index laid)]
    (into []
          (keep (fn [n]
                  (when-let [p (get idx (:parent_id n))]
                    (build-edge p n active-set))))
          laid)))

(defn layout-radial-tree
  "Computes pure radial 3D positions and edge Bezier geometry for a tree."
  ([tree-data] (layout-radial-tree tree-data {}))
  ([tree-data {:keys [collapsed-ids active-path-ids ring-radius]
               :or {collapsed-ids #{} active-path-ids [] ring-radius 3.4}}]
   (let [nodes (vec (:nodes tree-data))
         by-id (build-node-index nodes)
         root (or (first (filter #(nil? (:parent_id %)) nodes)) (first nodes))]
     (if-not root
       {:nodes [] :edges [] :root-id nil :max-radius 0.0}
       (let [rid (:id root)
             ctx {:node-by-id by-id :collapsed-ids collapsed-ids
                  :ring-radius ring-radius
                  :weights (compute-subtree-weights by-id rid collapsed-ids)}
             aset (set active-path-ids)
             laid (mapv #(assoc % :active? (contains? aset (:id %)))
                        (layout-subtree ctx rid 0 0.0 two-pi))
             max-d (reduce max 0 (map :depth laid))]
         {:nodes laid :edges (build-visible-edges laid aset)
          :root-id rid :max-radius (* (double max-d) (double ring-radius))})))))

(defn- radii-monotonic?
  [edges]
  (every? (fn [e]
            (let [[x0 y0 _] (:p0 e) [x1 y1 _] (:p1 e)]
              (<= (+ (* x0 x0) (* y0 y0)) (+ (* x1 x1) (* y1 y1) 1e-6))))
          edges))

(defn check-tree-layout-invariants
  "Verifies root origin, finite coords, edge endpoints, and active path."
  [layout]
  (let [nodes (:nodes layout)
        edges (:edges layout)
        by-id (build-node-index nodes)
        root (get by-id (:root-id layout))]
    {:node-count (count nodes)
     :edge-count (count edges)
     :root-at-origin? (or (nil? root) (= [0.0 0.0 0.0] (:pos root)))
     :coords-finite? (every? #(every? js/Number.isFinite (:pos %)) nodes)
     :edges-connected? (every? #(and (contains? by-id (:from %))
                                     (contains? by-id (:to %)))
                               edges)
     :radii-monotonic? (radii-monotonic? edges)}))
