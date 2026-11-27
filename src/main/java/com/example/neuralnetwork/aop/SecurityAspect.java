package com.example.neuralnetwork.aop;

import com.example.neuralnetwork.exception.AccessDeniedException;
import com.example.neuralnetwork.exception.AuthenticationRequiredException;
import com.example.neuralnetwork.security.Secured;
import com.example.neuralnetwork.security.SecurityContext;
import com.example.neuralnetwork.security.SecurityContextHolder;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.core.annotation.Order;

import java.util.Arrays;

/**
 * Aspect de <b>securite pedagogique</b> (Spring AOP, sans Spring Security).
 *
 * <p>Intercepte les methodes annotees {@link Secured} et, <b>avant</b>
 * l'execution :
 * <ol>
 *   <li>exige un {@link SecurityContext} dans le
 *       {@link SecurityContextHolder} (sinon
 *       {@link AuthenticationRequiredException}) ;</li>
 *   <li>exige au moins un role autorise (sinon
 *       {@link AccessDeniedException}) ; une liste de roles vide est une
 *       configuration invalide ({@link IllegalStateException}).</li>
 * </ol>
 * Si l'acces est accorde, la methode est executee via
 * {@link ProceedingJoinPoint#proceed()} et ses exceptions eventuelles sont
 * propagees <b>inchangees</b>.
 *
 * <p><b>Ordre :</b> {@code @Order(2)}, donc a l'interieur du
 * {@link LoggingAspect} ({@code @Order(1)}). Les refus sont ainsi journalises
 * en {@code FAILURE} par l'aspect de logging avant d'etre relances.
 *
 * <p><b>Limites (securite pedagogique) :</b>
 * <ul>
 *   <li>Spring AOP est base sur des proxies : seuls les appels passant par le
 *       proxy sont verifies ; les auto-invocations ({@code this.methode()}),
 *       les methodes {@code private}/{@code static}, les constructeurs et les
 *       classes/methodes {@code final} echappent a l'interception ;</li>
 *   <li>l'authentification est <b>simulee</b> : le contexte est fourni par le
 *       code appelant, sans mot de passe ni verification d'identite ;</li>
 *   <li>aucun systeme reel de gestion des utilisateurs, aucune persistance,
 *       aucun chiffrement ;</li>
 *   <li>{@link SecurityContextHolder} repose sur un {@link ThreadLocal} :
 *       nettoyage explicite requis, pas de propagation automatique entre
 *       threads.</li>
 * </ul>
 */
@Aspect
@Order(2)
public class SecurityAspect {

    /**
     * Verifie l'authentification et les roles avant d'executer la methode.
     *
     * @param joinPoint point de jonction
     * @param secured   annotation portee par la methode
     * @return resultat original de la methode
     * @throws Throwable exception originale ou exception de securite
     */
    @Around("@annotation(secured)")
    public Object checkAccess(ProceedingJoinPoint joinPoint, Secured secured) throws Throwable {
        String[] allowedRoles = secured.roles();
        if (allowedRoles.length == 0) {
            throw new IllegalStateException(
                    "@Secured sur " + operation(joinPoint) + " doit declarer au moins un role");
        }

        SecurityContext context = SecurityContextHolder.getContext()
                .orElseThrow(() -> new AuthenticationRequiredException(
                        "Acces refuse a " + operation(joinPoint)
                                + " : aucun utilisateur authentifie"));

        if (!context.hasAnyRole(allowedRoles)) {
            throw new AccessDeniedException(
                    "Acces refuse a " + operation(joinPoint)
                            + " pour l'utilisateur '" + context.username() + "'"
                            + " : roles autorises " + Arrays.toString(allowedRoles)
                            + ", roles possedes " + context.roles());
        }

        return joinPoint.proceed();
    }

    private static String operation(ProceedingJoinPoint joinPoint) {
        return joinPoint.getSignature().getDeclaringType().getSimpleName()
                + "#" + joinPoint.getSignature().getName();
    }
}
