;; Muhammad Abdullah; Abdul Rehman; Joseph Coombs
;; Goal (Prey)
;; MINIMAX with ALPHA-BETA pruning

;; Depth limits
(define g-max-depth 5)
(define g-local-search-depth 3)

(define g-infinity 1000000)
(define g-minus-infinity -1000000)

(define g-heatmap '())

(define g-init-heatmap
  (lambda ()
    (set! g-heatmap (make-vector num-col-row))

    (let loop ((y 0))
      (if (< y num-col-row)

          (begin
            (vector-set! g-heatmap y (make-vector num-col-row 0))
            (loop (+ y 1)))))))

(define g-get-heat
  (lambda (pos)
    (if (null? g-heatmap)

        0
        (vector-ref (vector-ref g-heatmap (cadr pos)) (car pos)))))

(define g-add-heat!
  (lambda (pos)

    (if (null? g-heatmap)
        (g-init-heatmap))

    (let* ((x (car pos))
           (y (cadr pos))
           (current (vector-ref (vector-ref g-heatmap y) x)))
      (vector-set! (vector-ref g-heatmap y) x (+ current 1)))))

(define g-manhattan
  (lambda (p1 p2)

    (+ (abs (- (car p1) (car p2)))
       (abs (- (cadr p1) (cadr p2))))))

;; main entry point called by get-next-goal0 in grid-chase.ss
(define get-next-goal
  (lambda (current-goal)
    (if (null? g-heatmap) (g-init-heatmap))
    ;; adjacent free tiles + staying in place

    (let* ((moves (append (adjacento current-goal) (list current-goal)))
           (best-move current-goal)
           (best-score g-minus-infinity)
           (alpha g-minus-infinity)
           (beta g-infinity))


      (let loop ((m moves) (current-alpha alpha))
        (if (null? m)
            (begin
              (g-add-heat! best-move)
              best-move)
            ;; prey moves to (car m)

            (let* ((score (g-minimax robot (car m) g-max-depth current-alpha beta #f))
                   ;; penalize staying still so prey keeps running

                   (adjusted-score
                     (if (equal? (car m) current-goal)
                         (- score 25)
                         score)))
              (if (> adjusted-score best-score)
                  (begin
                    (set! best-score adjusted-score)
                    (set! best-move (car m))))
              (loop (cdr m) (max current-alpha best-score))))))))

;; Alpha-Beta Minimax
(define g-minimax
  (lambda (r-pos g-pos depth alpha beta is-goal-turn)
    (cond

      ;; subtract depth from -infinity so delaying capture is preferred over immediate capture
      ((equal? r-pos g-pos) (- g-minus-infinity depth))

      ((<= depth 0) (g-evaluate r-pos g-pos))

      ;; Prey's turn (Maximizer)
      (is-goal-turn
       (let loop ((m (if (< (g-manhattan r-pos g-pos) 2)

                         ;; Mirror grid-chase.ss: if predator is 1 step away, prey freezes
                         (list g-pos)
                         (append (adjacento g-pos) (list g-pos))))
                  (max-eval g-minus-infinity)
                  (a alpha))
         (if (null? m)
             max-eval

             (let* ((eval (g-minimax r-pos (car m) (- depth 1) a beta #f))
                    (new-max (max max-eval eval))
                    (new-a (max a eval)))
               (if (<= beta new-a)
                   new-max
                   (loop (cdr m) new-max new-a))))))

      ;; Minimizer
      (else
       (let loop ((m (append (adjacento r-pos) (list r-pos)))
                  (min-eval g-infinity)
                  (b beta))
         (if (null? m)
             min-eval
             (let* ((eval (g-minimax (car m) g-pos (- depth 1) alpha b #t))
                    (new-min (min min-eval eval))
                    (new-b (min b eval)))
               (if (<= new-b alpha)
                   new-min
                   (loop (cdr m) new-min new-b)))))))))

;; farthestt Manhattan distance prey can reach within local-search-depth moves

(define g-local-max-distance
  (lambda (r-pos g-pos depth)

    (let ((here (g-manhattan r-pos g-pos)))
      (if (or (<= depth 0) (= here 0))
          here

          (let loop ((moves (adjacento g-pos))
                     (best here))
            (if (null? moves)
                best

                (loop (cdr moves)
                      (max best (g-local-max-distance r-pos (car moves) (- depth 1))))))))))

;; higher = safer for prey


(define g-evaluate
  (lambda (r-pos g-pos)
    (let* ((dist (g-manhattan r-pos g-pos))

           (local-dist (g-local-max-distance r-pos g-pos g-local-search-depth))
           (g-mobility (length (adjacento g-pos)))
           (r-mobility (length (adjacento r-pos)))
           (heat (g-get-heat g-pos))
           
           ;; Heavy penalty for 0- or 1-exit dead ends so prey does not trap itself
           (dead-end-penalty (if (<= g-mobility 1) 60 0)))
      (- (+ (* 12 dist)
            (* 10 (- local-dist dist))
            (* 18 g-mobility))
         (+ (* 3 r-mobility)
            (* 15 heat)
            dead-end-penalty)))))