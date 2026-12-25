(ns audit.evidential-view-test
  "CLJS unit and property tests for evidential-triplet, evidential schemas
   (rel_mean, rel_noisy_or, irrel, EvidentialTriplet), and evidential-view
   Hiccup rendering."
  (:require [audit.diag-inputs :as di]
            [audit.diag-schema :as ds]
            [audit.evidential-view :as ev]
            [cljs.test :refer [deftest is testing]]
            [clojure.string :as str]))

(defn- close?
  [a b]
  (< (js/Math.abs (- (double a) (double b))) 1e-9))

(defn- flatten-strings
  [tree]
  (->> (tree-seq coll? seq tree)
       (filter string?)
       (str/join " ")))

(deftest evidential-triplet-invariants-test
  (testing "Legacy score defaults to r=1, u=0, b=p, d=1-p"
    (let [t (di/evidential-triplet {:score 0.72})]
      (is (close? 0.72 (:p t)))
      (is (close? 1.0 (:r t)))
      (is (close? 0.0 (:u t)))
      (is (close? 0.72 (:b t)))
      (is (close? 0.28 (:d t)))
      (is (close? 1.0 (+ (:b t) (:d t) (:u t))))))
  (testing "Grid property: b + d + u = 1, r = 1 - u, b/r = p across (p, r)"
    (doseq [p [0.0 0.2 0.5 0.85 1.0]
            r [0.0 0.25 0.5 0.75 1.0]]
      (let [t (di/evidential-triplet {:score p :relevance r})]
        (is (close? 1.0 (+ (:b t) (:d t) (:u t))))
        (is (close? r (- 1.0 (:u t))))
        (when (pos? r)
          (is (close? p (/ (:b t) (:r t))))))))
  (testing "Uncertainty derivation and nil safety"
    (let [t (di/evidential-triplet {:score 0.8 :uncertainty 0.6})]
      (is (close? 0.4 (:r t)))
      (is (close? 0.6 (:u t)))
      (is (close? 0.32 (:b t)))
      (is (close? 0.08 (:d t))))
    (is (nil? (di/evidential-triplet {})))
    (is (nil? (di/evidential-triplet nil)))))

(deftest evidential-schema-validation-test
  (testing "rel_mean, rel_noisy_or, irrel, and EvidentialTriplet validate"
    (is (contains? (ds/schema-registry) :EvidentialTriplet))
    (doseq [op ["rel_mean" "rel_noisy_or"]]
      (let [nd {:kind "rubric"
                :children ["leaf_a"]
                :relevance_node "rel_a"
                :child_agg {:op op :params {:prior 0.5}}}]
        (is (true? (:ok? (ds/validate-judgment-node nd))))))
    (let [leaf {:kind "positive_description"
                :pos ["Relevant positive"]
                :neg ["Relevant negative"]
                :irrel ["Blank or off-topic content"]}]
      (is (true? (:ok? (ds/validate-judgment-node leaf)))))))

(deftest evidential-bar-hiccup-test
  (testing "High-relevance bar renders p/r/u badges and 3 BDU segments"
    (let [h (ev/evidential-bar {:score 0.8 :relevance 0.9})
          txt (flatten-strings h)
          nodes (tree-seq coll? seq h)]
      (is (= :div.diag-evidential-bar.diag-mt (first h)))
      (is (str/includes? txt "p=0.800"))
      (is (str/includes? txt "r=0.900"))
      (is (str/includes? txt "u=0.100"))
      (is (not (str/includes? txt "LOW RELEVANCE (u>=0.5)")))
      (is (some #(= "bdu-belief" (:class %)) (filter map? nodes)))
      (is (some #(= "bdu-uncertainty" (:class %)) (filter map? nodes)))
      (is (some #(= "bdu-disbelief" (:class %)) (filter map? nodes)))))
  (testing "Low-relevance bar (u >= 0.5) shows LOW RELEVANCE warning"
    (let [h (ev/evidential-bar {:score 0.6 :relevance 0.4})
          txt (flatten-strings h)]
      (is (str/includes? txt "LOW RELEVANCE (u>=0.5)"))))
  (testing "Missing score returns nil"
    (is (nil? (ev/evidential-bar {:node_id "x"})))))

(deftest irrel-pills-and-relevance-badge-test
  (testing "irrel-criteria-pills renders insufficient/out-of-scope pills"
    (let [h (ev/irrel-criteria-pills {:irrel ["Unrelated photo"]})
          txt (flatten-strings h)]
      (is (= :div.diag-irrel-pills (first h)))
      (is (str/includes? txt "Unrelated photo"))
      (is (str/includes? txt "insufficient / out-of-scope")))
    (is (nil? (ev/irrel-criteria-pills {:irrel []}))))
  (testing "relevance-badge renders Rel/Unc when present and nil otherwise"
    (let [h (ev/relevance-badge {:score 0.7 :relevance 0.35})
          txt (flatten-strings h)]
      (is (str/includes? txt "Rel 0.35"))
      (is (str/includes? txt "Unc 0.65"))
      (is (= "badge-fn" (:class (second h)))))
    (is (nil? (ev/relevance-badge {:score 0.7})))))

(deftest node-input-spec-evidential-propagation-test
  (testing "node-input-spec preserves irrel, relevance_node, and triplet"
    (let [bundle {:v0_policy {:policy_id "p" :judgments {}}
                  :final_policy
                  {:policy_id "p"
                   :judgments
                   {:r1 {:kind "rubric" :children ["c1"]
                         :child_agg {:op "rel_mean"} :relevance_node "rel_1"}
                    :c1 {:kind "positive_description"
                         :pos ["Yes"] :neg ["No"] :irrel ["Off-topic"]}}}}
          sample {:contributions
                  [{:node_id "r1" :score 0.75 :relevance 0.8}
                   {:node_id "c1" :score 0.9 :uncertainty 0.6}]}
          spec (di/node-input-spec bundle "r1" sample)
          child (first (:upstream_children spec))]
      (is (= "rel_1" (:relevance_node spec)))
      (is (close? 0.8 (:relevance spec)))
      (is (close? 0.2 (:uncertainty spec)))
      (is (= ["Off-topic"] (:irrel child)))
      (is (close? 0.4 (:relevance child)))
      (is (close? 0.6 (:uncertainty child))))))
