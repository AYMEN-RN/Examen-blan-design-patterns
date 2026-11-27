package com.example.neuralnetwork.security;

import java.lang.annotation.Documented;
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Declare qu'une methode exige un utilisateur authentifie possedant
 * <b>au moins un</b> des roles autorises.
 *
 * <p>Annotation <b>pedagogique</b> : elle est interpretee par
 * {@link SecurityAspect} uniquement lorsque la methode est appelee a travers un
 * proxy Spring. Un appel direct sur l'objet cible contourne la verification.
 *
 * <p>Exemple :
 * <pre>{@code @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
 * public void train(...) { ... }}</pre>
 */
@Documented
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface Secured {

    /**
     * Roles autorises (au moins un). Un role vide ou une liste vide est une
     * configuration invalide, detectee par l'aspect a l'execution.
     *
     * @return roles autorises
     */
    String[] roles();
}
