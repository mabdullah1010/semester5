:: Muhammad Abdullah
;; AI COM 316
;; November 18th 2026
;; NN0.ss and part3

;; uncomment the desired function

;; represents AND
(define threshold-weights '(((1.5 1 1))))



;; XOR
;(define threshold-weights '(((.6 1 -.5) (.6 -.5 1))
;                           ((.4 1 1))))

;; OR
;(define threshold-weights '(((0.5 1 1))))

;; 0 0 -> 0(1) + 0(1) - 0.5 = -0.5 = 0
;; 0 1 -> 0(1) + 1(1) - 0.5 = 0.5 = 1
;; 1 0 -> 1(1) + 0(1) -0.5 = 0.5 = 1
;; 1 1 -> 1(1) + 1(1) -0.5 = 1.5 = 1



;; NOT XOR
;(define threshold-weights '(((1.5 1 1) (-0.5 -1 -1))
;                           ((0.5 1 1))))

(define NN
  (lambda (lst)
    (NN2 lst threshold-weights)))

(define NN2
  (lambda (lst tw)
    (display lst)
    (newline)
    (if (null? tw)
      lst
    ;else
      (let ((next-level (get-next-level lst (car tw))))
         (NN2 next-level (cdr tw))))))

(define get-next-level
  (lambda (lst twl)
     (if (null? twl)
       '()
     ;else
       (cons (get-node lst (car twl)) (get-next-level lst (cdr twl))))))

(define get-node
  (lambda (lst twn)
    (let ((threshold (car twn))
          (weights (cdr twn)))
      (g (+ (get-activations lst weights) (- threshold))))))

(define get-activations
  (lambda (lst w)
    (if (null? lst)
       0
    ;else
       (+ (* (car lst) (car w)) (get-activations (cdr lst) (cdr w))))))

(define g
  (lambda (x)
    (if (> x 0) 1 0)))


;; Part3: Discuss how NNs can be used to help us in our search problem?

;; The main advantage of using neural networks is that we can use back propagation from previously recorded trajectories 
;; or reinforcement learning to tune weights over time and continuously improve the bot’s navigation and performance 
;; without any manual tweaks. A neural network can use the 4 immediate neighbor values to output the 
;; next action (up, down,left, right). The action depends on the activity of the neural network. 

;; The tiles in the grid environment have attributes like obstacle, height (low/medium/high) and 
;; stability (True/False), a neural network can take surrounding inputs and convert into a 
;; passability score between 0 and 1. This will help to generalise across unseen scenarios 
;; which has been quite a challenge for other methods. 
