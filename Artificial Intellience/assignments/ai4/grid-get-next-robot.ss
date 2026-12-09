;; Muhammad Abdullah; Abdul Rehman; Joseph Coombs
;; Robot (Predator)
;; MINIMAX with ALPHA-BETA pruning

(define r-max-depth 5)
(define r-local-search-depth 3)

(define r-infinity 1000000)
(define r-minus-infinity -1000000)


;; PERSISTENCE FACTOR - heat map
(define r-heatmap '())

(define r-init-heatmap
  (lambda ()
    (set! r-heatmap (make-vector num-col-row))
    (let loop ((y 0))
      (if (< y num-col-row)
          (begin

            (vector-set! r-heatmap y (make-vector num-col-row 0))
            (loop (+ y 1)))))))


(define r-get-heat

  (lambda (pos)
    (if (null? r-heatmap)
        0
        (vector-ref (vector-ref r-heatmap (cadr pos)) (car pos)))))

(define r-add-heat!
  (lambda (pos)

    (if (null? r-heatmap)
        (r-init-heatmap))

    (let* ((x (car pos))
           (y (cadr pos))

           (current (vector-ref (vector-ref r-heatmap y) x)))
      (vector-set! (vector-ref r-heatmap y) x (+ current 1)))))




(define get-next-robot
  (lambda (current-robot)

    (if (null? r-heatmap) (r-init-heatmap))
    (let* ((moves (append (adjacento current-robot) (list current-robot)))
           (best-move current-robot)
           (best-score r-minus-infinity)
           (alpha r-minus-infinity)
           (beta r-infinity))


      (let loop ((m moves) (current-alpha alpha))
        (if (null? m)
            (begin
              (r-add-heat! best-move)
              best-move)

            (let* ((score (r-minimax (car m) goal r-max-depth current-alpha beta #f))
                   (adjusted-score
                     (if (equal? (car m) current-robot)

                         (- score 30)
                         score)))

              (if (> adjusted-score best-score)
                  (begin
                    (set! best-score adjusted-score)
                    (set! best-move (car m))))


              (loop (cdr m) (max current-alpha best-score))))))))



(define r-minimax
  (lambda (r-pos g-pos depth alpha beta is-robot-turn)
    (cond

      ((equal? r-pos g-pos) (+ r-infinity depth))
      ((<= depth 0) (r-evaluate r-pos g-pos))
      (is-robot-turn
       (let loop ((m (append (adjacento r-pos) (list r-pos)))
                  (max-eval r-minus-infinity)
                  (a alpha))
         (if (null? m)
             max-eval

             (let* ((eval (r-minimax (car m) g-pos (- depth 1) a beta #f))
                    (new-max (max max-eval eval))
                    (new-a (max a eval)))
               (if (<= beta new-a)
                   new-max

                   (loop (cdr m) new-max new-a))))))

      (else
       (let loop ((m (if (< (+ (abs (- (car r-pos) (car g-pos)))
                               (abs (- (cadr r-pos) (cadr g-pos)))) 2)

                         (list g-pos)
                         (cons g-pos (adjacento g-pos))))
                  (min-eval r-infinity)
                  (b beta))
         (if (null? m)
             min-eval

             (let* ((eval (r-minimax r-pos (car m) (- depth 1) alpha b #t))
                    (new-min (min min-eval eval))
                    (new-b (min b eval)))
               (if (<= new-b alpha)
                   new-min
                   (loop (cdr m) new-min new-b)))))))))

(define r-local-best-distance
  (lambda (r-pos g-pos depth)

    (let ((here (+ (abs (- (car r-pos) (car g-pos)))
                   (abs (- (cadr r-pos) (cadr g-pos))))))
      (if (or (<= depth 0) (= here 0))
          here

          (let loop ((moves (adjacento r-pos))
                     (best here))
            (if (null? moves)
                best
                (loop (cdr moves)
                      (min best (r-local-best-distance (car moves) g-pos (- depth 1))))))))))





(define r-evaluate
  (lambda (r-pos g-pos)

    (let* ((dist (+ (abs (- (car r-pos) (car g-pos)))

                    (abs (- (cadr r-pos) (cadr g-pos)))))

           (local-dist (r-local-best-distance r-pos g-pos r-local-search-depth))
           (mobility (length (adjacento g-pos)))
           (heat (r-get-heat r-pos)))

      (+ (- 0 (+ (* 10 dist) mobility (* 20 heat)))
      
         (* 10 (- dist local-dist))))))