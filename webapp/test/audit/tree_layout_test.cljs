(ns audit.tree-layout-test
  "Unit and generative/property-style tests for radial tree layout,
   Cosmograph spec compiler, and audit state invariants."
  (:require [audit.cosmograph :as cosmos]
            [audit.fixture :as fixture]
            [audit.state :as st]
            [audit.tree-layout :as layout]
            [cljs.test :refer [deftest is testing]]))

(defn- gen-binary-tree
  "Generates a deterministic balanced binary tree up to max-depth."
  [max-depth]
  (let [n-nodes (dec (bit-shift-left 1 (inc max-depth)))]
    {:nodes
     (vec
      (for [i (range n-nodes)
            :let [d (int (js/Math.floor (/ (js/Math.log (inc i)) (js/Math.log 2))))
                  l (inc (* 2 i))
                  r (+ 2 (* 2 i))
                  leaf? (= d max-depth)]]
        {:id i :parent_id (when (pos? i) (quot (dec i) 2)) :depth d
         :is_leaf leaf? :feature (when-not leaf? (str "f_" i))
         :dimension (when-not leaf? (str "dim_" i))
         :kind (if (even? i) "positive_description" "contrastive_head")
         :threshold (when-not leaf? 0.25)
         :left_id (when-not leaf? l) :right_id (when-not leaf? r)
         :n_samples 100 :n_pos 20 :p_anger (/ (double (inc i)) n-nodes)}))}))

(deftest radial-tree-layout-invariants-test
  (testing "root at origin, finite coords, connected edges, monotonic radii"
    (doseq [d [1 2 3 4]]
      (let [tree (gen-binary-tree d)
            res (layout/layout-radial-tree
                 tree {:active-path-ids [0 1 3] :ring-radius 3.4})
            inv (layout/check-tree-layout-invariants res)]
        (is (= (count (:nodes tree)) (:node-count inv)))
        (is (:root-at-origin? inv))
        (is (:coords-finite? inv))
        (is (:edges-connected? inv))
        (is (:radii-monotonic? inv))))))

(deftest radial-tree-collapse-test
  (testing "collapsing a subtree hides its descendants and preserves invariants"
    (let [tree (gen-binary-tree 3)
          full (layout/layout-radial-tree tree)
          collapsed (layout/layout-radial-tree tree {:collapsed-ids #{2}})
          inv (layout/check-tree-layout-invariants collapsed)]
      (is (= 15 (count (:nodes full))))
      (is (= 9 (count (:nodes collapsed))))
      (is (:root-at-origin? inv))
      (is (:edges-connected? inv))
      (is (some #(and (= 2 (:id %)) (:collapsed? %)) (:nodes collapsed))))))

(deftest fixture-tree-active-path-test
  (testing "fixture tree highlights active path edges and nodes"
    (let [iter1 (second (:iterations fixture/fallback-data))
          pt (first (:audit_points fixture/fallback-data))
          path (second (:tree_path_by_iter pt))
          res (layout/layout-radial-tree (:tree iter1) {:active-path-ids path})]
      (is (= 5 (count (:nodes res))))
      (is (= 2 (count (filter :active? (:edges res)))))
      (is (= (set path) (set (map :id (filter :active? (:nodes res)))))))))

(deftest cosmograph-spec-invariants-test
  (testing "Cosmograph spec compiler satisfies coordinate, RGBA, and link bounds"
    (doseq [mode [:status :flips :continuous-loss]
            space [:3d :2d]
            r [0 1]]
      (let [spec (cosmos/build-cosmos-spec
                  fixture/fallback-data
                  {:iter-idx r :color-mode mode :selected-id 0 :space-mode space})
            inv (cosmos/check-cosmograph-invariants spec)]
        (is (:coords-in-space? inv))
        (is (:rgba-in-unit-range? inv))
        (is (:sizes-positive? inv))
        (is (:links-valid? inv))))))

(deftest state-queries-and-flips-test
  (testing "state query helpers compute status, flips, and continuous loss"
    (let [d fixture/fallback-data
          inv (st/check-state-invariants d 1)
          audit (st/point-audit-summary d 1 2)
          closs-fp (st/filter-continuous-loss
                    (:continuous_loss_examples d) {:kind-filter :fp})]
      (is (:valid-statuses? inv))
      (is (:closs-zero-flips? inv))
      (is (= :tp (:status audit)))
      (is (= :fn->tp (:flip audit)))
      (is (= 3 (count (:tree-trace audit))))
      (is (= 1 (count closs-fp))))))
