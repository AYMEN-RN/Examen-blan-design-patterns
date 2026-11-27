package com.example.neuralnetwork.aop;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;
import org.springframework.core.annotation.Order;

import java.util.Arrays;
import java.util.StringJoiner;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Aspect de <b>journalisation</b> (Spring AOP, sans Spring Boot).
 *
 * <p><b>Perimetre volontairement limite</b> aux methodes metier publiques du
 * reseau :
 * <ul>
 *   <li>{@code NeuralNetwork.train(double[][], double[][])} ;</li>
 *   <li>{@code NeuralNetwork.fit(double[][], double[][])} ;</li>
 *   <li>{@code NeuralNetwork.predict(double[])}.</li>
 * </ul>
 * Les getters ({@code stateType}, {@code layers}, {@code inputLayer}, ...),
 * les methodes techniques internes ({@code runTraining}, {@code transitionTo},
 * {@code doTraining}, {@code validateTrainingData}) et les methodes de
 * configuration ({@code subscribe}, {@code unsubscribe}) ne sont
 * <b>pas</b> journalises. Les couches et neurones ne sont pas des beans Spring :
 * {@code Layer.forward()} et {@code Neuron.propagate()} ne sont donc pas
 * interceptes.
 *
 * <p><b>Informations journalisees</b> : nom de classe, nom de methode,
 * arguments, duree en nanosecondes, succes (avec resultat) ou exception (type +
 * message). Niveau {@link Level#INFO} en succes, {@link Level#WARNING} en echec.
 *
 * <p><b>Preservation du comportement :</b> le resultat est renvoye tel quel et
 * l'exception eventuelle est relancee <b>inchangee</b>. Une defaillance du
 * logging elle-meme est avalee pour ne jamais masquer le resultat metier.
 *
 * <p><b>Ordre :</b> {@code @Order(1)}, donc a l'exterieur du
 * {@link SecurityAspect} ({@code @Order(2)}) : les refus de securite sont
 * journalises en {@code FAILURE} avant d'etre relances.
 *
 * <p><b>Limites de Spring AOP (proxy-based) :</b>
 * <ul>
 *   <li>seuls les appels <b>passant par le proxy</b> sont interceptes ;</li>
 *   <li>les <b>auto-invocations</b> ({@code this.train(...)},
 *       {@code this.runTraining(...)}) ne sont pas interceptees ;</li>
 *   <li>les methodes {@code private}/{@code static} et les constructeurs ne
 *       sont pas des points de jonction ;</li>
 *   <li>une classe ou une methode {@code final} n'est pas proxifiable par
 *       CGLIB. {@code NeuralNetwork} est volontairement non {@code final} et
 *       ses methodes metier sont surchargeables.</li>
 * </ul>
 */
@Aspect
@Order(1)
public class LoggingAspect {

    /** Nom du logger JUL, expose pour les tests et la configuration. */
    public static final String LOGGER_NAME = "com.example.neuralnetwork.aop.LoggingAspect";

    private static final Logger LOGGER = Logger.getLogger(LOGGER_NAME);

    /** Pointcut : entrainement par {@code train}. */
    @Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.train(..))")
    public void trainOperation() {
    }

    /** Pointcut : entrainement par {@code fit}. */
    @Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.fit(..))")
    public void fitOperation() {
    }

    /** Pointcut : prediction. */
    @Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.predict(..))")
    public void predictOperation() {
    }

    /** Pointcut commun aux methodes metier journalisees. */
    @Pointcut("trainOperation() || fitOperation() || predictOperation()")
    public void businessOperations() {
    }

    /**
     * Journalise l'appel autour de l'execution reelle.
     *
     * @param joinPoint point de jonction Spring AOP
     * @return le resultat original de la methode
     * @throws Throwable l'exception originale, relancee apres journalisation
     */
    @Around("businessOperations()")
    public Object logBusinessOperation(ProceedingJoinPoint joinPoint) throws Throwable {
        long start = System.nanoTime();
        try {
            Object result = joinPoint.proceed();
            long durationNanos = System.nanoTime() - start;
            log(Level.INFO, successMessage(joinPoint, durationNanos, result));
            return result;
        } catch (Throwable failure) {
            long durationNanos = System.nanoTime() - start;
            log(Level.WARNING, failureMessage(joinPoint, durationNanos, failure));
            throw failure;
        }
    }

    private static String successMessage(ProceedingJoinPoint joinPoint, long durationNanos, Object result) {
        return "SUCCESS " + operation(joinPoint)
                + " args=" + formatArguments(joinPoint.getArgs())
                + " duration=" + durationNanos + "ns"
                + " result=" + formatValue(result);
    }

    private static String failureMessage(ProceedingJoinPoint joinPoint, long durationNanos, Throwable failure) {
        String detail = failure.getMessage() == null
                ? failure.getClass().getName()
                : failure.getClass().getName() + ": " + failure.getMessage();
        return "FAILURE " + operation(joinPoint)
                + " args=" + formatArguments(joinPoint.getArgs())
                + " duration=" + durationNanos + "ns"
                + " exception=" + detail;
    }

    /** @return {@code Classe#methode}, ex. {@code NeuralNetwork#predict} */
    private static String operation(ProceedingJoinPoint joinPoint) {
        return joinPoint.getSignature().getDeclaringType().getSimpleName()
                + "#" + joinPoint.getSignature().getName();
    }

    private static String formatArguments(Object[] args) {
        if (args == null || args.length == 0) {
            return "[]";
        }
        StringJoiner joiner = new StringJoiner(", ", "[", "]");
        for (Object arg : args) {
            joiner.add(formatValue(arg));
        }
        return joiner.toString();
    }

    private static String formatValue(Object value) {
        if (value == null) {
            return "null";
        }
        if (value instanceof double[] array) {
            return Arrays.toString(array);
        }
        if (value instanceof double[][] matrix) {
            return Arrays.deepToString(matrix);
        }
        if (value instanceof Object[] array) {
            return Arrays.deepToString(array);
        }
        return String.valueOf(value);
    }

    /**
     * Journalisation defensive : une erreur du logging ne doit jamais modifier
     * le resultat ni masquer l'exception metier.
     */
    private static void log(Level level, String message) {
        try {
            LOGGER.log(level, message);
        } catch (RuntimeException ignored) {
            // Le comportement metier prime sur le logging.
        }
    }
}
